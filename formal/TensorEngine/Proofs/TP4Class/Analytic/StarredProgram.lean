import TensorEngine.Proofs.TP4Class.Analytic.Standard

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs Programs.NoRank.Initial
open scoped Topology BigOperators ENNReal

open private drawLaw_identity from TensorEngine.Proofs.TP4Class.Analytic.Standard

variable {k d : ℕ}

/-- Almost-sure bounds on fixed cubes give one envelope valid at every parameter setting. -/
private theorem cube_envelope {m : ℕ} (F : ∀ n, (Fin m → ℝ) → Draw k d n → ℝ)
    (hF : ∀ n, Continuous (fun x : (Fin m → ℝ) × Draw k d n => F n x.1 x.2))
    (hlocal : ∀ j : ℕ, ∃ B : ℝ, ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop,
      ∀ c, ‖c‖ ≤ (j : ℝ) → |F n c (z n)| ≤ B) :
    ∃ B : ℕ → ℝ, ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop,
      ∀ (j : ℕ) c, ‖c‖ ≤ (j : ℝ) → |F n c (z n)| ≤ B j := by
  classical
  let μ := widthLaw k d
  letI : IsProbabilityMeasure μ := by
    unfold μ widthLaw
    infer_instance
  choose b hb using hlocal
  let E (j t : ℕ) : Set (Samples k d) :=
    ⋃ n : ℕ, ⋃ c : Fin m → ℝ, ⋃ (_ : ‖c‖ ≤ (j : ℝ)), {z | (t : ℝ) < |F n c (z n)|}
  have memE (j t : ℕ) (z : Samples k d) :
      z ∈ E j t ↔ ∃ n c, ‖c‖ ≤ (j : ℝ) ∧ (t : ℝ) < |F n c (z n)| := by simp [E]
  have hmeas (j t : ℕ) : MeasurableSet (E j t) := by
    apply IsOpen.measurableSet
    exact isOpen_iUnion fun n => isOpen_iUnion fun c => isOpen_iUnion fun _ =>
      isOpen_lt continuous_const (((hF n).comp (continuous_const.prodMk (continuous_apply n))).abs)
  have hempty (j : ℕ) : μ (⋂ t, E j t) = 0 := by
    have h : ∀ᵐ z ∂μ, z ∉ ⋂ t, E j t := by
      filter_upwards [hb j] with z hz
      obtain ⟨N, hN⟩ := eventually_atTop.1 hz
      have hfirst (i : Fin N) : ∃ C : ℝ, ∀ c, ‖c‖ ≤ (j : ℝ) → |F i c (z i)| ≤ C := by
        have hc : Continuous (fun c : Fin m → ℝ => |F i c (z i)|) :=
          ((hF i).comp (continuous_id.prodMk continuous_const)).abs
        obtain ⟨C, hC⟩ := ((isCompact_closedBall (0 : Fin m → ℝ) (j : ℝ)).image hc).bddAbove
        refine ⟨C, fun c h => hC (Set.mem_image_of_mem _ ?_)⟩
        simpa only [Metric.mem_closedBall, dist_zero_right] using h
      choose C hC using hfirst
      obtain ⟨t, ht⟩ := exists_nat_gt (|b j| + ∑ i, |C i|)
      intro hzall
      obtain ⟨n, c, hc, hbad⟩ := (memE j t z).1 (Set.mem_iInter.1 hzall t)
      by_cases hn : N ≤ n
      · have hs : 0 ≤ ∑ i, |C i| := Finset.sum_nonneg fun _ _ => abs_nonneg _
        linarith only [ht, hbad, hN n hn c hc, le_abs_self (b j), hs]
      · let i : Fin N := ⟨n, lt_of_not_ge hn⟩
        have hi : |C i| ≤ ∑ v, |C v| :=
          Finset.single_le_sum (fun v _ => abs_nonneg (C v)) (Finset.mem_univ i)
        have hci : |F n c (z n)| ≤ C i := hC i c hc
        linarith only [ht, hbad, hci, le_abs_self (C i), hi, abs_nonneg (b j)]
    simpa only [ae_iff, not_not, Set.setOf_mem_eq] using h
  have hanti (j : ℕ) : Antitone (E j) := by
    intro t v htv z hz
    obtain ⟨n, c, hc, hv⟩ := (memE j v z).1 hz
    exact (memE j t z).2 ⟨n, c, hc, lt_of_le_of_lt (Nat.cast_le.mpr htv) hv⟩
  let δ (j : ℕ) := (2⁻¹ : ℝ≥0∞) ^ j
  have hδ (j : ℕ) : 0 < δ j := pos_iff_ne_zero.mpr (by simp [δ])
  have htail (j : ℕ) : ∃ t : ℕ, μ (E j t) < δ j := by
    have hlim := tendsto_measure_iInter_atTop (μ := μ)
      (fun t => (hmeas j t).nullMeasurableSet) (hanti j)
      (show ∃ t, μ (E j t) ≠ ⊤ from ⟨0, measure_ne_top _ _⟩)
    rw [hempty j] at hlim
    exact (hlim.eventually (gt_mem_nhds (hδ j))).exists
  choose t ht using htail
  have havoid : ∀ᵐ z ∂μ, ∀ᶠ j in atTop, z ∉ E j (t j) := by
    apply ae_eventually_notMem
    have hsum : (∑' j, δ j) ≠ ⊤ := by simp [δ, ENNReal.tsum_geometric_two]
    exact ne_top_of_le_ne_top hsum (ENNReal.tsum_le_tsum fun j => (ht j).le)
  refine ⟨fun j => max (b j) (t j : ℝ), ?_⟩
  filter_upwards [havoid, ae_all_iff.2 hb] with z hz hlocal'
  obtain ⟨M, hM⟩ := eventually_atTop.1 hz
  have hsmall := Filter.eventually_all.2 (fun i : Fin M => hlocal' i.val)
  filter_upwards [hsmall] with n hn
  intro j c hc
  by_cases hj : M ≤ j
  · exact (le_of_not_gt (fun h => hM j hj ((memE _ _ _).2 ⟨n, c, hc, h⟩))).trans
      (le_max_right _ _)
  · exact (hn ⟨j, lt_of_not_ge hj⟩ c hc).trans (le_max_left _ _)

/-- A larger panel only raises a nondecreasing envelope. -/
private theorem panel_le (N : Network k d) {X Y : Finset (Input d)} (h : X ⊆ Y) {B : ℝ → ℝ} (hB : Monotone B)
    {n : ℕ} (z : Draw k d n) : B (panelSize N X n z) ≤ B (panelSize N Y n z) :=
  hB (Finset.sum_le_sum_of_subset_of_nonneg h fun _ _ _ => abs_nonneg _)

theorem starUpper_mono (N : Network k d) {s t : Statistic k d} (ht : StarUpper N t)
    (he : ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, |s n (z n)| ≤ |t n (z n)|) : StarUpper N s := by
  obtain ⟨X, B, hB, h⟩ := ht
  refine ⟨X, B, hB, ?_⟩
  filter_upwards [h, he] with z hz hle
  filter_upwards [hz, hle] with n hn hl
  exact hl.trans hn

private theorem starUpper_congr (N : Network k d) {s t : Statistic k d}
    (he : ∀ᶠ n in atTop, ∀ z, s n z = t n z) (ht : StarUpper N t) : StarUpper N s :=
  starUpper_mono N ht (ae_of_all _ fun z => he.mono fun n hn => (congrArg abs (hn (z n))).le)

theorem starUpper_add (N : Network k d) {s t : Statistic k d} (hs : StarUpper N s) (ht : StarUpper N t) :
    StarUpper N (fun n z => s n z + t n z) := by
  classical
  obtain ⟨X, B, hB, h⟩ := hs
  obtain ⟨Y, C, hC, h'⟩ := ht
  refine ⟨X ∪ Y, B + C, hB.add hC, ?_⟩
  filter_upwards [h, h'] with z hz hz'
  filter_upwards [hz, hz'] with n hn hn'
  exact (abs_add_le _ _).trans (add_le_add (hn.trans (panel_le N Finset.subset_union_left hB _))
    (hn'.trans (panel_le N Finset.subset_union_right hC _)))

private theorem starUpper_norm {m : ℕ} (N : Network k d) (a : ∀ n, Draw k d n → Fin m → ℝ)
    (ha : ∀ i, StarUpper N (fun n z => a n z i)) :
    StarUpper N (fun n z => ‖a n z‖) := by
  classical
  choose X B hB h using ha
  let Y := Finset.univ.biUnion X
  refine ⟨Y, fun r => ∑ i, max (B i r) 0,
    Monotone.finsetSum fun i _ => (hB i).max monotone_const, ?_⟩
  filter_upwards [ae_all_iff.2 h] with z hz
  filter_upwards [Filter.eventually_all.2 hz] with n hn
  rw [abs_of_nonneg (norm_nonneg _)]
  apply (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun i _ => le_max_right _ _)).2
  intro i
  rw [Real.norm_eq_abs]
  have hY : X i ⊆ Y := Finset.subset_biUnion_of_mem X (Finset.mem_univ i)
  exact ((hn i).trans ((panel_le N hY (hB i) _).trans (le_max_left _ _))).trans
    (Finset.single_le_sum (fun j _ => le_max_right (B j _) 0) (Finset.mem_univ i))

/-- Bounds on fixed cubes compose with starred arguments through a nondecreasing majorant. -/
private theorem starUpper_cube {m : ℕ} (N : Network k d) (a : ∀ n, Draw k d n → Fin m → ℝ)
    (ha : ∀ i, StarUpper N (fun n z => a n z i)) (F : ∀ n, (Fin m → ℝ) → Draw k d n → ℝ) (B : ℕ → ℝ)
    (hF : ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, ∀ (j : ℕ) c, ‖c‖ ≤ (j : ℝ) → |F n c (z n)| ≤ B j) :
    StarUpper N (fun n z => F n (a n z) z) := by
  obtain ⟨X, R, hR, hRb⟩ := starUpper_norm N a ha
  let C (j : ℕ) := ∑ i ∈ Finset.range (j + 1), |B i|
  have hC : Monotone C := fun i j hij => Finset.sum_le_sum_of_subset_of_nonneg
    (Finset.range_subset_range.2 (Nat.succ_le_succ hij)) fun _ _ _ => abs_nonneg _
  have hBC (j : ℕ) : B j ≤ C j := (le_abs_self _).trans
    (Finset.single_le_sum (fun i _ => abs_nonneg (B i)) (Finset.self_mem_range_succ j))
  refine ⟨X, fun r => C ⌈R r⌉₊, hC.comp (Nat.ceil_mono.comp hR), ?_⟩
  filter_upwards [hF, hRb] with z hz hr
  filter_upwards [hz, hr] with n hn h
  exact (hn _ (a n (z n)) (((le_abs_self _).trans h).trans (Nat.le_ceil _))).trans (hBC _)

private theorem starUpper_continuous {m : ℕ} (N : Network k d) (a : ∀ n, Draw k d n → Fin m → ℝ)
    (ha : ∀ i, StarUpper N (fun n z => a n z i)) {f : (Fin m → ℝ) → ℝ} (hf : Continuous f) :
    StarUpper N (fun n z => f (a n z)) := by
  have hcompact (r : ℕ) : ∃ B : ℝ, ∀ c : Fin m → ℝ, ‖c‖ ≤ (r : ℝ) → |f c| ≤ B := by
    obtain ⟨B, hB⟩ := ((isCompact_closedBall (0 : Fin m → ℝ) (r : ℝ)).image hf.abs).bddAbove
    refine ⟨B, fun c hc => hB (Set.mem_image_of_mem _ ?_)⟩
    simpa only [Metric.mem_closedBall, dist_zero_right] using hc
  choose B hB using hcompact
  exact starUpper_cube N a ha (fun _ c _ => f c) B
    (ae_of_all _ fun _ => Eventually.of_forall fun _ => hB)

/-- Scalar-only continuous moments are read after bounding their preceding arguments on a cube. -/
private theorem starUpper_program (N : Network k d) {K : ℕ} (j : ℕ) :
    ∀ {m : ℕ} (P : Program k (d + 1) m), SmoothThrough P K j →
      ∀ (a : ∀ n, Draw k d n → Fin m → ℝ),
        (∀ i, StarUpper N (fun n z => a n z i)) →
        ∀ (o : Readout m (d + 1) K), o.Regular →
          StarUpper N (fun n z => P.eval o (a n z) z) := by
  induction j with
  | zero =>
    intro m P hP a ha o ho
    have hψ (b : ℕ) (hb : b ≤ K) : Joint (P.ψ b) :=
      (hP.2 b hb).resolve_right fun h => (Nat.not_lt_zero b) h.1
    obtain ⟨hcont, hcube⟩ := iv_readout_uniform P (0 : Fin (d+1) → ℝ) 1 hP.1 hψ o ho
    have hlocal (j : ℕ) : ∃ B : ℝ, ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop,
        ∀ c : Fin m → ℝ, ‖c‖ ≤ (j : ℝ) → |P.eval o c (z n)| ≤ B := by
      obtain ⟨B, hB⟩ := ((isCompact_closedBall (0 : Fin m → ℝ) (j : ℝ)).image hcont.abs).bddAbove
      let E (n : ℕ) : Set (Draw k d n) :=
        {z | ∃ c : Fin m → ℝ, ‖c‖ ≤ (j : ℝ) ∧ 1 < |P.eval o c z - P.limit 0 1 o c|}
      have hsum : ∑' n, drawLaw k d n (E n) ≠ ⊤ := by
        simpa only [drawLaw_identity, E, Rate.SummableRate] using hcube (j : ℝ) (Nat.cast_nonneg j) 1 one_pos
      refine ⟨1 + B, ?_⟩
      filter_upwards [ProgramsAS.ae_eventually_of_summable hsum (widthLaw k d)
        (fun n (z : Samples k d) => z n) (fun n => measurable_pi_apply n)
        (fun n => Measure.infinitePi_map_eval (drawLaw k d) n)] with z hz
      filter_upwards [hz] with n hn
      intro c hc
      have hgap : |P.eval o c (z n) - P.limit 0 1 o c| ≤ 1 :=
        le_of_not_gt fun h => hn ⟨c, hc, h⟩
      have hcball : c ∈ Metric.closedBall (0 : Fin m → ℝ) (j : ℝ) := by
        simpa only [Metric.mem_closedBall, dist_zero_right] using hc
      calc
        _ = |(P.eval o c (z n) - P.limit 0 1 o c) + P.limit 0 1 o c| := by rw [sub_add_cancel]
        _ ≤ _ := (abs_add_le _ _).trans (add_le_add hgap (hB (Set.mem_image_of_mem _ hcball)))
    obtain ⟨B, hB⟩ := cube_envelope (fun _ c z => P.eval o c z)
      (fun n => continuous_eval P hP.1 (fun b hb => Or.inl (hψ b hb)) o ho n) hlocal
    exact starUpper_cube N a ha (fun _ c z => P.eval o c z) B hB
  | succ j ih =>
    intro m P hP a ha o ho
    by_cases hb : j ≤ K ∧ ParameterOnly (P.ψ j)
    · obtain ⟨hfree, hreg⟩ := freeMoment_smooth P hP
      obtain ⟨F, hF, hread⟩ := hb.2
      have hsnoc (s : Statistic k d) (hs : StarUpper N s) :
          ∀ i, StarUpper N (fun n z => (Fin.snoc (α := fun _ => ℝ) (a n z) (s n z) i : ℝ)) := by
        intro i
        refine Fin.lastCases (motive := fun i => StarUpper N
          (fun n z => (Fin.snoc (α := fun _ => ℝ) (a n z) (s n z) i : ℝ))) ?_ (fun i => ?_) i
        · simpa only [Fin.snoc_last] using hs
        · simpa only [Fin.snoc_castSucc] using ha i
      let b (n : ℕ) (z : Draw k d n) := P.momentAt K (a n z) z
      have he (n : ℕ) (hn : 0 < n) (z : Draw k d n) :=
        freeMoment_eval P hb.1 ⟨F, hF, hread⟩ hn z (a n z)
      have hzero : StarUpper N (fun _ _ => 0) :=
        ⟨∅, fun _ => 0, monotone_const, ae_of_all _ fun _ => Eventually.of_forall fun _ => abs_zero.le⟩
      have hprev (i : Fin j) : StarUpper N (fun n z => b n z i) := by
        let oi : Readout m (d + 1) K := .moment ⟨i, Nat.lt_succ_of_le (i.isLt.le.trans hb.1)⟩
        refine starUpper_congr N ?_ (ih (P.freeMoment j) hfree (fun n z => Fin.snoc (a n z) 0)
          (hsnoc (fun _ _ => 0) hzero) oi.ignoreExtra (hreg oi trivial))
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        exact fun z => ((he n hn z).1 0 i i.isLt).symm
      have hargs (i : Fin (m + j)) :
          StarUpper N (fun n z => Fin.append (a n z) (fun i : Fin j => b n z i) i) := by
        induction i using Fin.addCases with
        | left i => simpa only [Fin.append_left] using ha i
        | right i => simpa only [Fin.append_right] using hprev i
      have hbT : StarUpper N (fun n z => b n z j) := by
        refine starUpper_congr N ?_ (starUpper_continuous N _ hargs hF)
        filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
        intro z
        change IV.momV (fixed P.ψ (a n z)) z.1 (P.rows K (a n z) z) j = _
        rw [IV.momV_eq (ψ := fixed P.ψ (a n z)) z.1 (P.rows K (a n z) z) j, dif_pos hb.1]
        simp only [fixed, hread, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        exact mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hn.ne')
      refine starUpper_congr N ?_ (ih (P.freeMoment j) hfree (fun n z => Fin.snoc (a n z) (b n z j))
        (hsnoc (fun n z => b n z j) hbT) o.ignoreExtra (hreg o ho))
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      exact fun z => ((he n hn z).2 o).symm
    · refine ih P ⟨hP.1, fun b hK => ?_⟩ a ha o ho
      rcases hP.2 b hK with h | ⟨hlt, h⟩
      · exact Or.inl h
      · have hne : b ≠ j := fun e => hb ⟨e ▸ hK, e ▸ h⟩
        exact Or.inr ⟨by omega, h⟩

private theorem scale_le_one {n : ℕ} (hn : 0 < n) {e : ℝ} (he : 0 ≤ e) :
    widthScale n e ≤ 1 := by
  have hn' : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
  exact Real.rpow_le_one_of_one_le_of_nonpos hn' (neg_nonpos.mpr he)

/-- Every external scalar in the SGD program is controlled by the initial logits on a finite panel. -/
theorem represented_starUpper (N : Network k d) {s : Statistic k d} (hs : Represented N s) :
    StarUpper N s := by
  obtain ⟨m, K, reg, P, o, hφ, hψ, ho, he⟩ := hs
  have hreg (i : Fin m) : StarUpper N ((reg i).value N) := by
    cases reg i with
    | scale e he =>
      refine ⟨∅, fun _ => 1, monotone_const, ae_of_all _ fun _ => ?_⟩
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      exact (abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) (-e))).le.trans (scale_le_one hn he)
    | initial ξ => exact starUpper_initialLogit N ξ
  refine starUpper_congr N ?_ (starUpper_program N (K+1) P
    ⟨fun j _ => hφ j, fun j hj => (hψ j).imp id (fun h => ⟨Nat.lt_succ_of_le hj, h⟩)⟩
    (fun n z i => (reg i).value N n z) hreg o ho)
  exact (eventually_gt_atTop (0 : ℕ)).mono fun n hn => he n hn

private theorem starUpper_unscale (N : Network k d) {s : Statistic k d} {e : ℝ} (he : 0 ≤ e)
    (hs : StarUpper N (normalized s e)) : StarUpper N s := by
  obtain ⟨X, B, hm, hB⟩ := hs
  refine ⟨X, B, hm, ?_⟩
  filter_upwards [hB] with z hz
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n h hn
  have hp : 0 < widthScale n e := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn) _
  calc
    |s n (z n)| = |s n (z n) / widthScale n e| * widthScale n e := by
      rw [abs_div, abs_of_pos hp, div_mul_cancel₀ _ hp.ne']
    _ ≤ |s n (z n) / widthScale n e| :=
      mul_le_of_le_one_right (abs_nonneg _) (scale_le_one hn he)
    _ ≤ _ := h

/-- Pseudostability bounds all executed logits and feature changes, including Gaussian readout initialization [MP:32–46, 606–611]. -/
theorem stable_of_pseudostable [NeZero d] (N : Network k d) (hφ : Smooth N.act)
    (hne : ∃ x, N.act x ≠ 0) (hp : N.param.Pseudostable) : Stable N := by
  refine ⟨(initial_iff N hφ hne).2 hp.1, ?_⟩
  intro u t ξ
  constructor
  · intro kind l
    have hbody : 0 ≤ N.param.r := hp.2.1
    rw [AbcParam.r, Finset.le_inf'_iff] at hbody
    have hprefix : 0 ≤ prefixRate N.param l :=
      (Finset.le_inf'_iff _ _).2 fun j _ => hbody j (Finset.mem_univ j)
    obtain ⟨X, B, hm, hB⟩ := starUpper_unscale N (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hprefix)
      (represented_starUpper N (encode_hidden_change N hφ hp u t kind l ξ))
    refine ⟨X, fun r => 1 + B r, monotone_const.add hm, ?_⟩
    filter_upwards [hB] with z hz
    filter_upwards [hz] with n hn
    let r := Soundness.rms (change N kind u t l ξ (z n))
    change |r ^ 2| ≤ _ at hn
    change |r| ≤ _
    rw [abs_of_nonneg (sq_nonneg r)] at hn
    rw [abs_of_nonneg (Soundness.rms_nonneg _)]
    nlinarith only [hn, sq_nonneg (r - 1 / 2)]
  · obtain ⟨hu, hi⟩ := encode_readout_terms N hφ hp u t ξ
    have hB := starUpper_unscale N (sub_nonneg.mpr hp.2.2.1) (represented_starUpper N hu)
    have hC := starUpper_unscale N (sub_nonneg.mpr hp.2.2.2) (represented_starUpper N hi)
    refine starUpper_congr N (Eventually.of_forall fun n z => ?_)
      (starUpper_add N (starUpper_add N hB hC) (starUpper_initialLogit N ξ))
    exact sub_eq_iff_eq_add.mp (logit_change (initWeights N.param z) (state N u t z) N.act ξ)

/-- The whole uniform edge is stable [TP4:2532–2537]. -/
theorem uniform_stable (k d : ℕ) [NeZero d] {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    ∀ᶠ φ in paperActivations, Stable (model (uniform (k + 1) t) d φ) := by
  have hp := (uniform_spec (L := k+1) ht).1.1
  filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
  exact stable_of_pseudostable _ hφ ha.1 hp

/-- The NTP endpoint keeps both initialization stability and the training bounds [TP4:618–656]. -/
theorem ntp_stable (k d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model (ntp (k + 1)) d φ) := by
  rw [← uniform_half (L := k+1)]
  exact uniform_stable k d ⟨by norm_num, le_rfl⟩

/-- Standard parametrization meets the training bounds for learning-rate exponent at least one [TP4:895–898]. -/
theorem standard_stable (k d : ℕ) [NeZero d] (c : ℝ) (hc : 1 ≤ c) :
    ∀ᶠ φ in paperActivations, Stable (model (standard (k + 1) c) d φ) := by
  filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
  exact stable_of_pseudostable _ hφ ha.1 ((standard_stable_iff (L := k + 1) c).2 hc)

end TensorEngine.TP4Class.Analytic
