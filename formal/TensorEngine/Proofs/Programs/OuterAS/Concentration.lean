import TensorEngine.Proofs.Programs.OuterAS.Clipping
import TensorEngine.Proofs.Programs.OuterAS.Stability
import TensorEngine.Proofs.Programs.Rate.Stab

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

open Rate
open Limits (PseudoLipschitz)
variable {M d : ℕ} (P : ScalarProgram M d)

theorem opBad_exp (M n : ℕ) : matsLaw M n (NoRank.opBad M n) ≤
    M * ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) := by
  unfold NoRank.opBad
  refine (measure_iUnion_fintype_le _ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin M, ENNReal.ofReal ((81 * Real.exp (-8)) ^ n) :=
      Finset.sum_le_sum fun w _ => Stab.opNorm_bad_le M w n
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

theorem opBad_invSq (M : ℕ) : InvSqRate fun n => matsLaw M n (NoRank.opBad M n) :=
  rateIdeal_invSqRate.mono (fun n => measure_iUnion_fintype_le _ _)
    (rateIdeal_invSqRate.finset_sum Finset.univ fun w _ => opNorm_I rateIdeal_invSqRate (M := M) w)

/-- P73 (21) in the tail form needed at a single grid point. -/
theorem rowMoment_tail_on_cube (K q k : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ t C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t ≤ Outer.momA q (P.rows K c n W)} ≤ ENNReal.ofReal (C / (n : ℝ) ^ k) := by
  sorry

/-- One higher moment controls interpolation from the mesh of spacing 1/n, as in P73 (22)–(26). -/
theorem rowMoment_grid_bound (K q : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ Q : ℕ, ∀ (k : ℕ) (t C : ℝ), 0 ≤ C →
      (∀ᶠ n : ℕ in atTop, ∀ z : Fin d → Fin (2 * ⌈(n : ℝ) * B⌉₊ + 1),
        matsLaw M n {W | t ≤ Outer.momA Q (P.rows K (NoRank.gridPt n B z) n W)} ≤
          ENNReal.ofReal (C / (n : ℝ) ^ (k + d))) →
      ∃ D : ℝ, 0 ≤ D ∧ ∀ n, 1 ≤ n → matsLaw M n
        {W | ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧ t + 1 < Outer.momA q (P.rows K c n W)} ≤
          matsLaw M n (NoRank.opBad M n) + ENNReal.ofReal (D / (n : ℝ) ^ k) := by
  sorry

/-- P73 (26): grid tails of order k+d leave order k and a single exponential operator tail. -/
theorem rowMoment_cube (K q k : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ t C : ℝ, 0 ≤ C ∧ ∀ n, 1 ≤ n → matsLaw M n
      {W | ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧ t < Outer.momA q (P.rows K c n W)} ≤
        matsLaw M n (NoRank.opBad M n) + ENNReal.ofReal (C / (n : ℝ) ^ k) := by
  obtain ⟨Q, hgrid⟩ := rowMoment_grid_bound P K q hB
  obtain ⟨t, C, hC, ht⟩ := rowMoment_tail_on_cube P K Q (k + d) (B := B + 2) (by linarith)
  refine ⟨t + 1, hgrid k t C hC ?_⟩
  filter_upwards [ht, eventually_ge_atTop 1] with n hn hpos
  exact fun z => hn _ (NoRank.norm_gridPt_le hpos hB z)

theorem rowMoment_cube_invSq (K q : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ t : ℝ, InvSqRate fun n => matsLaw M n
      {W | ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧ t < Outer.momA q (P.rows K c n W)} := by
  obtain ⟨t, C, _, h⟩ := rowMoment_cube P K q 2 hB
  obtain ⟨D, hD, hop⟩ := opBad_invSq M
  refine ⟨t, D + ENNReal.ofReal C, ENNReal.add_ne_top.2 ⟨hD, ENNReal.ofReal_ne_top⟩, ?_⟩
  intro n hn
  rw [ENNReal.add_div]
  exact (h n hn).trans (add_le_add (hop n hn) (ofReal_div_sq C (by omega : n ≠ 0)).le)

variable {K : ℕ} {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}

/-- P68 (20)–(24) upgrade the existing in-probability theorem at a fixed scalar vector. -/
theorem fixed_avg_invSq (hf : PseudoLipschitz f L p) (c : Fin d → ℝ) :
    CvI InvSqRate (fun n => matsLaw M n) (fun n W => P.avg f c n W) (P.ketAvg f c) := by
  obtain ⟨C, D, _, hD, hstab⟩ := avg_near_reference P K hf
  have hgood := (Outer.master_xO (mat := P.mat) (tr := P.tr) (σ := P.scale) (kernPL_at P c) K).2.2
  -- Test the full executed row at order 8D to control its largest norm.
  let g (u : Fin (K + K) → ℝ) := ‖u‖ ^ (8 * D)
  obtain ⟨Lg, pg, hg⟩ := NoRank.pl_normPow (K + K) (8 * D)
  have hm : CvP (fun n => matsLaw M n) (fun n W => P.avg g c n W) (P.ketAvg g c) :=
    hgood.2 g Lg pg hg
  let δ : ℝ := 1 / (4 * D : ℝ)
  have hδ : 0 < δ := by
    have hDpos : (0 : ℝ) < D := by exact_mod_cast (show 0 < D by omega)
    dsimp [δ]
    positivity
  have hr : Tendsto (fun n : ℕ => (n : ℝ) ^ δ) atTop atTop :=
    (tendsto_rpow_atTop hδ).comp tendsto_natCast_atTop_atTop
  refine ProgramsAS.cvI_invSq_of_typical hδ fun ε hε => ?_
  -- Each of the three exceptions has vanishing probability at the reference draw.
  let A (n : ℕ) := {W : Idx M n → ℝ | ε / 2 ≤ |P.avg f c n W - P.ketAvg f c|}
  have hA : Outer.Vanish (fun n => matsLaw M n) A := hgood.2 f L p hf (ε / 2) (half_pos hε)
  have hop : Outer.Vanish (fun n => matsLaw M n) (NoRank.opBad M) := NoRank.opBad_tendsto M
  refine ⟨fun n => (NoRank.opBad M n ∪ {W | P.ketAvg g c + 1 ≤ P.avg g c n W}) ∪ A n,
    (hop.union (Outer.CvP.vanish_gt hm)).union hA, ?_⟩
  have hcut : ∀ᶠ n : ℕ in atTop, P.ketAvg g c + 1 ≤ (n : ℝ) :=
    tendsto_natCast_atTop_atTop.eventually_ge_atTop _
  filter_upwards [eventually_ge_atTop 1, hcut, hr.eventually_ge_atTop 1,
    hr.eventually_ge_atTop ‖c‖, hr.eventually_gt_atTop (C / (ε / 2))] with n hn hcutn hr1 hc hlarge
  intro W hW V hdist
  let r := (n : ℝ) ^ δ
  have hr0 : 0 ≤ r := zero_le_one.trans hr1
  -- The fixed moment cutoff is eventually at most n, which bounds each reference row by r.
  have hmW : P.avg g c n W < P.ketAvg g c + 1 :=
    lt_of_not_ge fun h => hW (Or.inl (Or.inr h))
  have hrows : ∀ i, ‖P.rows K c n W i‖ ≤ r :=
    ProgramsAS.rows_le_of_rowMom hD hn (G := P.rows K c n W) (hmW.le.trans hcutn)
  have href : |P.avg f c n W - P.ketAvg f c| < ε / 2 := lt_of_not_ge fun h => hW (Or.inr h)
  -- At radius r, √n = r^(2D), so the stability error reduces to C/r^D.
  have h4 : r ^ (4 * D) = (n : ℝ) := ProgramsAS.rpow_pow_eq hD
  have hsqrt : √(n : ℝ) = r ^ (2 * D) := by
    rw [← h4, show 4 * D = 2 * D * 2 by ring, pow_mul, Real.sqrt_sq (pow_nonneg hr0 _)]
  have hrsqrt : r ≤ √(n : ℝ) := by
    rw [hsqrt]
    exact le_self_pow₀ hr1 (by omega)
  have hgap := hstab n r c c W V hr1 hrsqrt (fun h => hW (Or.inl (Or.inl h))) hc hrows
    hdist.le (by simpa only [sub_self, norm_zero, mul_zero] using hr0)
  have hpow : 0 < r ^ D := pow_pos (lt_of_lt_of_le zero_lt_one hr1) _
  have hsmall : C * r ^ D / √n < ε / 2 := by
    rw [hsqrt, two_mul D, pow_add, mul_div_mul_right _ _ hpow.ne', div_lt_iff₀ hpow]
    have hbound : C / (ε / 2) < r ^ D := hlarge.trans_le (le_self_pow₀ hr1 (by omega))
    exact ((div_lt_iff₀ (half_pos hε)).1 hbound).trans_eq (mul_comm _ _)
  calc
    |P.avg f c n V - P.ketAvg f c| ≤
        |P.avg f c n V - P.avg f c n W| + |P.avg f c n W - P.ketAvg f c| := abs_sub_le _ _ _
    _ < ε / 2 + ε / 2 := add_lt_add (hgap.trans_lt hsmall) href
    _ = ε := add_halves ε

/-- P73 §5 stability at the limiting scalars, with a deterministic radius for each tolerance. -/
theorem local_avg_invSq (hf : PseudoLipschitz f L p) (c₀ : Fin d → ℝ) (ε : ℝ) (hε : 0 < ε) :
    ∃ δ > (0 : ℝ), InvSqRate fun n => matsLaw M n
      {W | ∃ c : Fin d → ℝ, ‖c - c₀‖ < δ ∧ ε ≤ |P.avg f c n W - P.ketAvg f c₀|} := by
  obtain ⟨q, hq⟩ := avg_of_close_scalars P K hf
  let b := ‖c₀‖ + 1
  have hb : 1 ≤ b := by
    dsimp [b]
    linarith [norm_nonneg c₀]
  obtain ⟨t, ht⟩ := rowMoment_cube_invSq P K q (zero_le_one.trans hb)
  let B := max b t
  obtain ⟨δ, hδ, hclose⟩ := hq B (hb.trans (le_max_left b t)) (ε / 2) (half_pos hε)
  have hfixed := fixed_avg_invSq P hf c₀ (ε / 2) (half_pos hε)
  refine ⟨min 1 δ, lt_min one_pos hδ, rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one) ?_
    (rateIdeal_invSqRate.add (rateIdeal_invSqRate.add (opBad_invSq M) ht) hfixed)⟩
  filter_upwards [eventually_ge_atTop 1] with n hn
  let E := {W : Idx M n → ℝ | ∃ c : Fin d → ℝ, ‖c‖ ≤ b ∧ t < Outer.momA q (P.rows K c n W)}
  let A := {W : Idx M n → ℝ | ε / 2 ≤ |P.avg f c₀ n W - P.ketAvg f c₀|}
  have hsub : {W | ∃ c : Fin d → ℝ, ‖c - c₀‖ < min 1 δ ∧ ε ≤ |P.avg f c n W - P.ketAvg f c₀|} ⊆
      (NoRank.opBad M n ∪ E) ∪ A := by
    rintro W ⟨c, hc, herr⟩
    by_contra hu
    have hop : W ∉ NoRank.opBad M n := fun h => hu (Or.inl (Or.inl h))
    have hm (s : Fin d → ℝ) (hs : ‖s‖ ≤ b) : Outer.momA q (P.rows K s n W) ≤ B := by
      refine le_trans (le_of_not_gt ?_) (le_max_right b t)
      exact fun h => hu (Or.inl (Or.inr ⟨s, hs, h⟩))
    have hf0 : |P.avg f c₀ n W - P.ketAvg f c₀| < ε / 2 := lt_of_not_ge fun h => hu (Or.inr h)
    have hc₀ : ‖c₀‖ ≤ b := by
      dsimp [b]
      linarith
    have hcb : ‖c‖ ≤ b := by
      have htri := norm_add_le (c - c₀) c₀
      rw [sub_add_cancel] at htri
      dsimp [b]
      linarith [hc.trans_le (min_le_left _ _)]
    have hg := hclose hn W c₀ c hop (hc₀.trans (le_max_left b t)) (hcb.trans (le_max_left b t))
      (hm c₀ hc₀) (hm c hcb) (hc.trans_le (min_le_right _ _))
    linarith [abs_sub_le (P.avg f c n W) (P.avg f c₀ n W) (P.ketAvg f c₀)]
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))

end TensorEngine.Programs.OuterAS
