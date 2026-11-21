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

/-- A reference moment of order 8D bounds the change of the order-q moment on a Gaussian ball. -/
private theorem rowMoment_near_reference (K q : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ D : ℕ, 1 ≤ D ∧ ∀ᶠ n : ℕ in atTop, ∀ (c c' : Fin d → ℝ) (W V : Idx M n → ℝ),
      W ∉ NoRank.opBad M n → ‖c‖ ≤ B → Outer.momA (8 * D) (P.rows K c n W) ≤ n →
      √(∑ e, (V e - W e) ^ 2) ≤ (n : ℝ) ^ (1 / (4 * D : ℝ)) → √n * ‖c' - c‖ ≤ 1 →
      |Outer.momA q (P.rows K c' n V) - Outer.momA q (P.rows K c n W)| < 1 := by
  have htest : ∃ (L : ℝ) (p : ℕ),
      PseudoLipschitz (fun u : Fin (K + K) → ℝ => (1 + ‖u‖) ^ q) L p := by
    cases q with
    | zero => exact ⟨0, 0, fun u v => by simp⟩
    | succ j => exact ⟨_, _, Limits.pseudoLipschitz_one_add_norm_pow j⟩
  obtain ⟨L, p, hf⟩ := htest
  obtain ⟨C, D, hC, hD, hnear⟩ := avg_near_reference P K hf
  refine ⟨D, hD, ?_⟩
  have hlim : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / (4 * D : ℝ))) atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  filter_upwards [eventually_ge_atTop 1, hlim.eventually_gt_atTop (C + B)] with n hn hlarge
  intro c c' W V hop hc hm hd hcc
  let R := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hCR : C < R := (le_add_of_nonneg_right hB).trans_lt hlarge
  have hR : 1 ≤ R := hC.trans hCR.le
  obtain ⟨hbound, hsmall⟩ := NoRank.stab_small hD hCR hC
  have hRn : R ≤ √n := calc
    R ≤ R ^ D := le_self_pow₀ hR (by omega)
    _ ≤ C * R ^ D := le_mul_of_one_le_left (pow_nonneg (zero_le_one.trans hR) D) hC
    _ ≤ √n := hbound
  -- Dropping the one in the moment weight gives the row bound required by stability.
  have hraw : (∑ i, ‖P.rows K c n W i‖ ^ (8 * D)) / n ≤ n := by
    refine le_trans (b := Outer.momA (8 * D) (P.rows K c n W)) ?_ hm
    unfold Outer.momA
    refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
    exact pow_le_pow_left₀ (norm_nonneg _) (by linarith) _
  have hcR : ‖c‖ ≤ R := hc.trans ((le_add_of_nonneg_left (zero_le_one.trans hC)).trans hlarge.le)
  exact (hnear n R c c' W V hR hRn hop hcR (ProgramsAS.rows_le_of_rowMom hD hn hraw)
    hd (hcc.trans hR)).trans_lt hsmall

/-- P73 (21) in the tail form needed at a single grid point. -/
theorem rowMoment_tail_on_cube (K q k : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ t C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t ≤ Outer.momA q (P.rows K c n W)} ≤ ENNReal.ofReal (C / (n : ℝ) ^ k) := by
  obtain ⟨D, hD, hnear⟩ := rowMoment_near_reference P K q hB
  have hη : 0 < ENNReal.ofReal (1 / 8) := ENNReal.ofReal_pos.2 (by norm_num)
  obtain ⟨t, ht⟩ := rowMoment_tight_uniform P K q hB _ hη
  obtain ⟨s, hs⟩ := rowMoment_tight_uniform P K (8 * D) hB _ hη
  let j := 2 * D * k
  refine ⟨t + 1, ((j : ℝ) + √2) ^ (2 * j), by positivity, ?_⟩
  have hop := (NoRank.opBad_tendsto M).eventually (gt_mem_nhds hη)
  filter_upwards [hnear, ht, hs, hop, eventually_ge_atTop ⌈s⌉₊, eventually_ge_atTop 1]
    with n hnear_n ht_n hs_n hop_n hns hn c hc
  let T (a : ℕ) (W : Idx M n → ℝ) := Outer.momA a (P.rows K c n W)
  let bad := (NoRank.opBad M n ∪ {W | s < T (8 * D) W}) ∪ {W | t < T q W}
  -- The three exceptional probabilities sum to at most 3/8, uniformly in c.
  have hbad : matsLaw M n bad ≤ ENNReal.ofReal (1 / 2) := by
    refine (measure_union_le _ _).trans ((add_le_add ((measure_union_le _ _).trans
      (add_le_add hop_n.le (hs_n c hc))) (ht_n c hc)).trans ?_)
    rw [← ENNReal.ofReal_add (by norm_num) (by norm_num), ← ENNReal.ofReal_add (by norm_num) (by norm_num)]
    exact ENNReal.ofReal_le_ofReal (by norm_num)
  have hA : 1 / 2 ≤ (matsLaw M n).real badᶜ := by
    have hb := ENNReal.toReal_mono ENNReal.ofReal_ne_top hbad
    rw [ENNReal.toReal_ofReal (by norm_num)] at hb
    change (matsLaw M n).real bad ≤ 1 / 2 at hb
    have hu := measureReal_union_le (μ := matsLaw M n) bad badᶜ
    rw [Set.union_compl_self, probReal_univ] at hu
    linarith
  let R := (n : ℝ) ^ (1 / (4 * D : ℝ))
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hRpos : 0 < R := Real.rpow_pos_of_pos hn' _
  have hsn : s ≤ (n : ℝ) := (Nat.le_ceil s).trans (by exact_mod_cast hns)
  have habs (W : Idx M n → ℝ) : |T q W - 0| = T q W := by
    rw [sub_zero, abs_of_nonneg (Outer.momA_nonneg q (P.rows K c n W))]
  -- Every matrix within radius R of a typical reference has its moment below t + 1.
  have hdev := ProgramsAS.deviation_le_of_typical j (T := T q) (t := 0) (ε := t + 1) (r := R)
    hRpos hA fun W hW V hd => by
      simp only [bad, Set.mem_compl_iff, Set.mem_union, Set.mem_setOf_eq, not_or, not_lt] at hW
      obtain ⟨⟨hopW, h8⟩, hq⟩ := hW
      have hdiff := hnear_n c c W V hopW hc (h8.trans hsn) hd.le (by simp)
      change |T q V - T q W| < 1 at hdiff
      rw [habs]
      linarith [(abs_lt.mp hdiff).2]
  -- The distance moment of order 2j supplies precisely the requested power of n.
  have hj : 2 * j = 4 * D * k := by
    dsimp only [j]
    ring
  have hpow : R ^ (2 * j) = (n : ℝ) ^ k := by
    rw [hj, pow_mul, ProgramsAS.rpow_pow_eq hD]
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal (by simpa only [habs, hpow] using hdev)

/-- One higher moment controls interpolation from the mesh of spacing 1/n, as in P73 (22)–(26). -/
theorem rowMoment_grid_bound (K q : ℕ) {B : ℝ} (hB : 0 ≤ B) :
    ∃ Q : ℕ, ∀ (k : ℕ) (t C : ℝ), 0 ≤ C →
      (∀ᶠ n : ℕ in atTop, ∀ z : Fin d → Fin (2 * ⌈(n : ℝ) * B⌉₊ + 1),
        matsLaw M n {W | t ≤ Outer.momA Q (P.rows K (NoRank.gridPt n B z) n W)} ≤
          ENNReal.ofReal (C / (n : ℝ) ^ (k + d))) →
      ∃ D : ℝ, 0 ≤ D ∧ ∀ n, 1 ≤ n → matsLaw M n
        {W | ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧ t + 1 < Outer.momA q (P.rows K c n W)} ≤
          matsLaw M n (NoRank.opBad M n) + ENNReal.ofReal (D / (n : ℝ) ^ k) := by
  obtain ⟨e, _, hnear⟩ := rowMoment_near_reference P K q (B := B + 2) (by linarith)
  refine ⟨max q (8 * e), ?_⟩
  intro k t C hC hgrid
  let A := (2 * B + 3) ^ d * C
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hnear.and (hgrid.and (eventually_ge_atTop ⌈t⌉₊)))
  refine ⟨max A ((N : ℝ) ^ k), (pow_nonneg (Nat.cast_nonneg N) k).trans (le_max_right _ _), ?_⟩
  intro n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  by_cases hNn : N ≤ n
  · obtain ⟨hloc, hprob, hnt⟩ := hN n hNn
    have htn : t ≤ (n : ℝ) := (Nat.le_ceil t).trans (by exact_mod_cast hnt)
    let E (z : Fin d → Fin (2 * ⌈(n : ℝ) * B⌉₊ + 1)) : Set (Idx M n → ℝ) :=
      {W | t ≤ Outer.momA (max q (8 * e)) (P.rows K (NoRank.gridPt n B z) n W)}
    -- At a good grid point the same higher moment bounds both the reference rows and the readout.
    have hsub : {W | ∃ c : Fin d → ℝ, ‖c‖ ≤ B ∧ t + 1 < Outer.momA q (P.rows K c n W)} ⊆
        NoRank.opBad M n ∪ ⋃ z, E z := by
      rintro W ⟨c, hc, hct⟩
      by_cases hop : W ∈ NoRank.opBad M n
      · exact Or.inl hop
      right
      obtain ⟨z, hcz⟩ := NoRank.exists_gridPt hn hc
      refine Set.mem_iUnion.2 ⟨z, ?_⟩
      by_contra hnot
      let g := NoRank.gridPt n B z
      have hz : Outer.momA (max q (8 * e)) (P.rows K g n W) < t := lt_of_not_ge hnot
      have h8 := (Outer.momA_mono (le_max_right q (8 * e)) (P.rows K g n W)).trans (hz.le.trans htn)
      have hq := (Outer.momA_mono (le_max_left q (8 * e)) (P.rows K g n W)).trans_lt hz
      -- Mesh spacing 1/n costs at most one in the scaled scalar distance.
      have hcc : √n * ‖c - g‖ ≤ 1 := calc
        _ ≤ √n * (1 / n) := mul_le_mul_of_nonneg_left hcz (Real.sqrt_nonneg _)
        _ ≤ 1 := by
          rw [mul_one_div, div_le_one hn']
          exact Real.sqrt_le_self_iff.2 (Or.inr (by exact_mod_cast hn))
      have hdist : √(∑ i, (W i - W i) ^ 2) ≤ (n : ℝ) ^ (1 / (4 * e : ℝ)) := by
        simpa using (Real.rpow_nonneg hn'.le (1 / (4 * e : ℝ)))
      have hdiff := hloc g c W W hop (NoRank.norm_gridPt_le hn hB z) h8 hdist hcc
      linarith only [hct, hq, (abs_lt.mp hdiff).2]
    -- Count the operator event once, then sum the assumed tails over the grid.
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add le_rfl ?_))
    refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun z _ => hprob z).trans ?_)
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun]
    simp only [Fintype.card_fin]
    rw [nsmul_eq_mul, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (by positivity)]
    apply ENNReal.ofReal_le_ofReal
    -- Rescale the numerator in the existing grid count to keep exactly k powers of n.
    have hcard := NoRank.grid_card_le (r := d) hn hB
      (y := C * n / (n : ℝ) ^ k) (by positivity)
    have hweight : C * n / (n : ℝ) ^ k / (n : ℝ) ^ (d + 1) = C / (n : ℝ) ^ (k + d) := by
      rw [pow_succ, pow_add]
      field_simp [hn'.ne'] <;> ring
    have hcoef : (2 * B + 3) ^ d * (C * n / (n : ℝ) ^ k) / n = A / (n : ℝ) ^ k := by
      dsimp [A]
      field_simp [hn'.ne'] <;> ring
    rw [hweight, hcoef] at hcard
    push_cast at hcard ⊢
    exact hcard.trans (div_le_div_of_nonneg_right (le_max_left _ _) (pow_nonneg hn'.le k))
  · -- For the finitely many smaller widths, the enlarged constant pays for probability one.
    have hp : (n : ℝ) ^ k ≤ (N : ℝ) ^ k :=
      pow_le_pow_left₀ hn'.le (by exact_mod_cast (lt_of_not_ge hNn).le) k
    have hone : 1 ≤ max A ((N : ℝ) ^ k) / (n : ℝ) ^ k := by
      rw [le_div_iff₀ (pow_pos hn' k), one_mul]
      exact hp.trans (le_max_right _ _)
    refine prob_le_one.trans (le_add_left ?_)
    simpa only [ENNReal.ofReal_one] using ENNReal.ofReal_le_ofReal hone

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
