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
  sorry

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
