/- x* is executed-stable at every depth: the init pre-activations, the backprop vectors and the one-step changes
   are O_P(1) (hidden weights have operator norm O(1) after the 1/√n scaling, normalised steps have O(1) Frobenius
   gain), the init output tends to 0, and every weight's local action is O_P(1). -/
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.StableBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP tight_const)

variable {k d : ℕ} (S : Setup k d)

/-- Tightness from an eventual pointwise bound that holds off a vanishing set. -/
private lemma tight_of_le_on {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X Y : ∀ n, Ω n → ℝ} {P : ∀ n, Ω n → Prop} (hX : Tight μ X)
    (hP : Tendsto (fun n => μ n {ω | ¬P n ω}) atTop (𝓝 0)) (h : ∀ᶠ n in atTop, ∀ ω, P n ω → Y n ω ≤ X n ω) :
    Tight μ Y :=
  tight_of_bad hX (tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hP
    (Eventually.of_forall fun _ => zero_le) (h.mono fun n hn => measure_mono fun ω hω => by
      by_contra hc
      exact absurd (hn ω (not_not.1 hc)) (not_le.2 hω)))

/-- A layer's RMS against its rate: `layerRms ≤ (layerRms / n^e) n^e`, the normalised size a `BigOP` bounds. -/
private lemma layerRms_le_rate {n : ℕ} (hn : 0 < n) (f : Par k d n → ℝ) (l : Fin (k + 1)) (e : ℝ) :
    layerRms f l ≤ layerRms f l / (n : ℝ) ^ e * (n : ℝ) ^ e :=
  (div_mul_cancel₀ _ (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) e).ne').ge

private lemma rate_nonneg {n : ℕ} (f : Par k d n → ℝ) (l : Fin (k + 1)) (e : ℝ) :
    0 ≤ layerRms f l / (n : ℝ) ^ e :=
  div_nonneg (Real.sqrt_nonneg _) (Real.rpow_nonneg (Nat.cast_nonneg n) e)

/-- The normalised step's layer RMS is `O(n^μ)` deterministically. -/
lemma bigOP_step (hS : Hyp S) (p : Coord k → ℝ) (l : Fin (k + 1)) :
    BigOP (law k d) (fun _ z => layerRms (S.step p (S.init p z)) l) (p (l, .mu)) :=
  (tight_const (S.c (l, .mu))).mono (Eventually.of_forall fun n _ =>
    div_le_of_le_mul₀ (Real.rpow_nonneg (Nat.cast_nonneg n) _) (hS.consts _).le (S.layerRms_step_le hS p _ l))

/-- O_P(1) pre-activations have O_P(1) activations: rms(φ ∘ v) ≤ |φ(0)| + L rms v. -/
lemma tight_rms_phi (hS : Hyp S) {v : ∀ n, (Par k d n → ℝ) → Fin n → ℝ}
    (h : Tight (law k d) fun n z => rms (v n z)) : Tight (law k d) fun n z => rms (S.φ ∘ v n z) := by
  obtain ⟨L, hL⟩ := hS.lip
  exact ((tight_const |S.φ 0|).add (h.const_mul L.2)).mono
    (Eventually.of_forall fun n z => S.rms_phi_le hL _)

private lemma nat_mul_rpow_neg_one_le (n : ℕ) : (n : ℝ) * (n : ℝ) ^ (-1 : ℝ) ≤ 1 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · rw [Real.rpow_neg_one, mul_inv_cancel₀ (Nat.cast_pos.2 hn).ne']

section Helpers

variable {S} {p : Coord k → ℝ}
  (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ))
  {Δ : ∀ n, (Par k d n → ℝ) → Par k d n → ℝ}
  (hΔ : ∀ l, BigOP (law k d) (fun n z => layerRms (Δ n z) l) (p (l, .mu)))

include hp in
/-- The init pre-activations are O_P(1) when the non-readout init exponents are x*'s. -/
private lemma tight_hInit (hS : Hyp S) (m : ℕ) : Tight (law k d) fun _ z => rms (S.hInit p z m) := by
  obtain ⟨L, hL⟩ := hS.lip
  induction m with
  | zero =>
    exact ((Programs.Tight.of_tendsto _ (cvP_rms_in (k := k) S.x)).const_mul (hS.consts (0, .sigma)).le).mono
      (Eventually.of_forall fun n z => (S.rms_hInit_zero hp hS z).le)
  | succ m ih =>
    by_cases hm : m < k - 1
    · have hc := (hS.consts (hidL ⟨m, hm⟩, .sigma)).le
      exact tight_of_le_on (((tight_const |S.φ 0|).add (ih.const_mul L.2)).const_mul
          (a := 8 * S.c (hidL ⟨m, hm⟩, .sigma)) (mul_nonneg (by norm_num) hc))
        (P := fun n z => Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n) 8)
        (opNorm_hidden ⟨m, hm⟩) (Eventually.of_forall fun n z hop => S.rms_hInit_succ_le hp hS hL z hm hop)
    · refine (tight_const 0).mono (Eventually.of_forall fun n z => ?_)
      simp [Setup.hInit, S.pre_succ_of_ge _ _ hm, rms]

include hp hΔ in
/-- The one-step changes of the pre-activations are O_P(1) when the non-readout exponents are x*'s. -/
private lemma tight_change (hS : Hyp S) (m : ℕ) :
    Tight (law k d) fun n z => rms fun i => S.pre (S.init p z + Δ n z) (S.init p z + Δ n z) m i - S.hInit p z m i := by
  obtain ⟨L, hL⟩ := hS.lip
  induction m with
  | zero =>
    refine ((hΔ 0).mul (tight_const (d * rms S.x)) fun _ _ => mul_nonneg (Nat.cast_nonneg d) (rms_nonneg _)).mono ?_
    filter_upwards [eventually_gt_atTop 0] with n hn z
    exact (S.rms_change_zero_le hp hS z (rate_nonneg _ _ _) (layerRms_le_rate hn _ _ _)).trans_eq (mul_assoc _ _ _)
  | succ m ih =>
    by_cases hm : m < k - 1
    · have hσ := (hS.consts (hidL ⟨m, hm⟩, .sigma)).le
      refine tight_of_le_on (((hΔ (hidL ⟨m, hm⟩)).mul
          ((tight_const |S.φ 0|).add ((tight_hInit hp hS m).const_mul L.2))
          fun _ _ => add_nonneg (abs_nonneg _) (mul_nonneg L.2 (rms_nonneg _))).add
          ((((hΔ (hidL ⟨m, hm⟩)).add (tight_const (8 * S.c (hidL ⟨m, hm⟩, .sigma)))).const_mul L.2).mul ih
            fun _ _ => rms_nonneg _))
        (P := fun n z => Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n) 8)
        (opNorm_hidden ⟨m, hm⟩) ?_
      filter_upwards [eventually_gt_atTop 0] with n hn z hop
      exact S.rms_change_succ_le hp hS hL z hm hop (rate_nonneg _ _ _) (layerRms_le_rate hn _ _ _)
    · refine (tight_const 0).mono (Eventually.of_forall fun n z => ?_)
      simp [Setup.hInit, S.pre_succ_of_ge _ _ hm, rms]

omit hp in
/-- Backprop's size: `n · rms(∂f/∂h)` at distance `r` from the readout is O_P(1) at x*. -/
private lemma tight_bpR (hS : Hyp S) (r : ℕ) :
    Tight (law k d) fun n z => n * rms (S.bpR (S.init (xstar k) z) r) := by
  obtain ⟨L, hL⟩ := hS.lip
  have hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, xstar k (l, κ) = xstar k (l, κ) := fun _ _ _ => rfl
  induction r with
  | zero =>
    refine ((Programs.Tight.of_tendsto _ (cvP_rms_out (k := k) (d := d))).const_mul
      (a := L * S.c (Fin.last k, .sigma)) (mul_nonneg L.2 (hS.consts _).le)).mono
      (Eventually.of_forall fun n z => ?_)
    have h := S.rms_bpR_zero_le hS hL (xstar k) z
    rw [xstar_last_sigma hS.depth] at h
    calc (n : ℝ) * rms (S.bpR (S.init (xstar k) z) 0)
        ≤ n * (L * (S.c (Fin.last k, .sigma) * (n : ℝ) ^ (-1 : ℝ)) * rms fun j => z (.inr (.inr j))) :=
          mul_le_mul_of_nonneg_left h (Nat.cast_nonneg n)
      _ = (L * S.c (Fin.last k, .sigma) * rms fun j => z (.inr (.inr j))) * (n * (n : ℝ) ^ (-1 : ℝ)) := by ring
      _ ≤ (L * S.c (Fin.last k, .sigma) * rms fun j => z (.inr (.inr j))) * 1 :=
          mul_le_mul_of_nonneg_left (nat_mul_rpow_neg_one_le n)
            (mul_nonneg (mul_nonneg L.2 (hS.consts _).le) (rms_nonneg _))
      _ = _ := by ring
  | succ r ih =>
    by_cases hr : r + 1 < k
    · have hm : k - 2 - r < k - 1 := by omega
      have hc := (hS.consts (hidL ⟨k - 2 - r, hm⟩, .sigma)).le
      refine tight_of_le_on (ih.const_mul (a := L * (8 * S.c (hidL ⟨k - 2 - r, hm⟩, .sigma)))
          (mul_nonneg L.2 (mul_nonneg (by norm_num) hc)))
        (P := fun n z => Programs.Stab.OpNormLe
          (fun i j => z (.inr (.inl (⟨k - 2 - r, hm⟩, i, j))) / Real.sqrt n) 8)
        (opNorm_hidden ⟨k - 2 - r, hm⟩) (Eventually.of_forall fun n z hop => ?_)
      calc (n : ℝ) * rms (S.bpR (S.init (xstar k) z) (r + 1))
          ≤ n * (L * (8 * S.c (hidL ⟨k - 2 - r, hm⟩, .sigma)) * rms (S.bpR (S.init (xstar k) z) r)) :=
            mul_le_mul_of_nonneg_left (S.rms_bpR_succ_le hp hS hL z hr ⟨k - 2 - r, hm⟩ rfl hop)
              (Nat.cast_nonneg n)
        _ = _ := by ring
    · refine (tight_const 0).mono (Eventually.of_forall fun n z => ?_)
      have : S.bpR (S.init (xstar k) z) (r + 1) = fun _ => 0 := by
        funext i
        simp [Setup.bpR, hr]
      simp [this, rms]

include hp hΔ in
/-- A non-readout weight's local action ΔW·u(θ₀) is O_P(1). -/
private lemma tight_action_pre (hS : Hyp S) {l : ℕ} (hl : l < k) :
    Tight (law k d) fun n z => rms (S.pre (Δ n z) (S.init p z) l) := by
  cases l with
  | zero =>
    refine ((hΔ 0).mul (tight_const (d * rms S.x)) fun _ _ => mul_nonneg (Nat.cast_nonneg d) (rms_nonneg _)).mono ?_
    filter_upwards [eventually_gt_atTop 0] with n hn z
    rw [S.pre_zero]
    exact (Setup.rms_dstep_in_le hp hS.depth hn (rate_nonneg _ _ _) (layerRms_le_rate hn _ _ _) _).trans_eq
      (mul_assoc _ _ _)
  | succ m =>
    have hm : m < k - 1 := by omega
    refine ((hΔ (hidL ⟨m, hm⟩)).mul (tight_rms_phi S hS (tight_hInit hp hS m)) fun _ _ => rms_nonneg _).mono ?_
    filter_upwards [eventually_gt_atTop 0] with n hn z
    rw [S.pre_succ _ _ hm]
    exact Setup.rms_dstep_hid_le hp hn ⟨m, hm⟩ (rate_nonneg _ _ _) (layerRms_le_rate hn _ _ _) _

end Helpers

lemma bigOP_hInit (hS : Hyp S) (m : ℕ) : BigOP (law k d) (fun _ z => rms (S.hInit (xstar k) z m)) 0 :=
  bigOP_zero_iff.2 (tight_hInit (fun _ _ _ => rfl) hS m)

lemma bigOP_bp (hS : Hyp S) (m : ℕ) : BigOP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) m)) 0 :=
  bigOP_zero_iff.2 (tight_bpR hS (k - 1 - m))

/-- The non-readout changes are O_P(1) whatever the readout's exponents. -/
lemma bigOP_change (hS : Hyp S) {p : Coord k → ℝ}
    (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ)) (m : ℕ) :
    BigOP (law k d) (fun _ z => rms fun i => S.hStep p z m i - S.hInit p z m i) 0 :=
  bigOP_zero_iff.2 (tight_change hp (Δ := fun _ z => S.step p (S.init p z)) (bigOP_step S hS p) hS m)

private lemma rpow_neg_one_mul_sqrt {n : ℕ} (hn : 0 < n) : (n : ℝ) ^ (-1 : ℝ) * Real.sqrt n = 1 / Real.sqrt n := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  rw [Real.rpow_neg_one]
  field_simp
  exact Real.sq_sqrt (Nat.cast_nonneg n)

lemma f0_cvP (hS : Hyp S) : CvP (law k d) (fun _ z => S.f0 (xstar k) z) 0 := by
  have hc := (hS.consts (Fin.last k, .sigma)).le
  intro ε hε
  refine ENNReal.tendsto_nhds_zero.2 fun δ hδ => ?_
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨η, hη0, hηδ⟩ := ENNReal.lt_iff_exists_nnreal_btwn.1 hδ2
  have hη : 0 < (η : ℝ) := NNReal.coe_pos.2 (ENNReal.coe_pos.1 hη0)
  set t : ℝ := 1 / Real.sqrt η with ht_def
  have ht : 0 < t := by positivity
  have ht2 : 1 / t ^ 2 = η := by
    rw [ht_def, div_pow, Real.sq_sqrt hη.le]
    field_simp
  obtain ⟨B, hB⟩ := tight_rms_phi S hS (tight_hInit (S := S) (fun _ _ _ => rfl) hS (k - 1)) (δ / 2) hδ2
  have hlarge : ∀ᶠ n : ℕ in atTop, t * S.c (Fin.last k, .sigma) * |B| / ε < Real.sqrt n :=
    (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop).eventually_gt_atTop _
  filter_upwards [hB, hlarge, eventually_gt_atTop 0] with n h1 h2 hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  have h3 := f0_tail S hS (xstar k) ht n
  rw [xstar_last_sigma hS.depth, ht2, ENNReal.ofReal_coe_nnreal] at h3
  calc law k d n {z | ε ≤ |S.f0 (xstar k) z - 0|}
      ≤ law k d n ({z | t * (S.c (Fin.last k, .sigma) * (n : ℝ) ^ (-1 : ℝ) * Real.sqrt n *
          rms (S.φ ∘ S.hInit (xstar k) z (k - 1))) < |S.f0 (xstar k) z|} ∪
          {z | B < rms (S.φ ∘ S.hInit (xstar k) z (k - 1))}) := by
        refine measure_mono fun z hz => ?_
        by_contra hc'
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc' hz
        obtain ⟨hz1, hz2⟩ := hc'
        have h5 : S.c (Fin.last k, .sigma) * (n : ℝ) ^ (-1 : ℝ) * Real.sqrt n *
            rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) ≤ S.c (Fin.last k, .sigma) * (1 / Real.sqrt n) * |B| := by
          rw [mul_assoc (S.c _) _ (Real.sqrt n), rpow_neg_one_mul_sqrt hn]
          exact mul_le_mul_of_nonneg_left (hz2.trans (le_abs_self B))
            (by positivity)
        have h6 : t * S.c (Fin.last k, .sigma) * |B| < ε * Real.sqrt n := by
          linarith [(div_lt_iff₀ hε).1 h2]
        have h7 : t * (S.c (Fin.last k, .sigma) * (1 / Real.sqrt n) * |B|) < ε := by
          rw [show t * (S.c (Fin.last k, .sigma) * (1 / Real.sqrt n) * |B|) =
            t * S.c (Fin.last k, .sigma) * |B| / Real.sqrt n by ring, div_lt_iff₀ hs]
          exact h6
        rw [sub_zero] at hz
        linarith [mul_le_mul_of_nonneg_left h5 ht.le]
    _ ≤ _ := measure_union_le _ _
    _ ≤ δ / 2 + δ / 2 := add_le_add (h3.trans hηδ.le) h1
    _ = δ := ENNReal.add_halves δ

/-- Every probe at x* is O_P(1) after any step whose every layer RMS is O_P(n^μ) (μ x*'s). -/
theorem stable_of_step (hS : Hyp S) {Δ : ∀ n, (Par k d n → ℝ) → Par k d n → ℝ}
    (hΔ : ∀ l, BigOP (law k d) (fun n z => layerRms (Δ n z) l) (xstar k (l, .mu))) (q : Probe k) :
    BigOP (law k d) (fun n z => S.probeAt (S.init (xstar k) z) (S.init (xstar k) z + Δ n z) q) 0 := by
  obtain ⟨L, hL⟩ := hS.lip
  have hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, xstar k (l, κ) = xstar k (l, κ) := fun _ _ _ => rfl
  have hσ := xstar_last_sigma hS.depth
  have hμ := xstar_last_mu hS.depth
  have hH := tight_hInit (S := S) hp hS
  have hD := tight_change (S := S) hp hΔ hS
  rw [bigOP_zero_iff]
  rcases q with (t | t | l)
  · rcases t with (m | m | _)
    · exact hH m
    · exact tight_rms_phi S hS (hH m)
    · exact (Programs.Tight.of_tendsto _ ((f0_cvP S hS).comp abs continuous_abs.continuousAt)).mono
        (Eventually.of_forall fun n z => (rms_fin_one _).le)
  · rcases t with (m | m | _)
    · exact hD m
    · exact ((hD m).const_mul L.2).mono (Eventually.of_forall fun n z => S.rms_phi_sub_le hL _ _)
    · have hX1 := (hΔ (Fin.last k)).mul
        ((tight_const |S.φ 0|).add (((hH (k - 1)).add (hD (k - 1))).const_mul L.2))
        fun n z => add_nonneg (abs_nonneg _) (mul_nonneg L.2 (add_nonneg (rms_nonneg _) (rms_nonneg _)))
      have hX2 := Tight.mul ((Programs.Tight.of_tendsto _ (cvP_rms_out (k := k) (d := d))).const_mul
        (hS.consts (Fin.last k, .sigma)).le) ((hD (k - 1)).const_mul L.2)
        fun n z => mul_nonneg L.2 (rms_nonneg _)
      refine (hX1.add hX2).mono ?_
      filter_upwards [eventually_gt_atTop 0] with n hn z
      exact (rms_fin_one _).trans_le <| S.abs_f1_sub_f0_le hS hL hσ hμ z (rate_nonneg _ _ _) (layerRms_le_rate hn _ _ _)
  · simp only [Setup.probeAt, add_sub_cancel_left]
    split_ifs with hl
    · exact tight_action_pre hp hΔ hS hl
    · obtain rfl : l = Fin.last k := Fin.eq_last_of_not_lt hl
      refine ((hΔ (Fin.last k)).mul (tight_rms_phi S hS (hH (k - 1))) fun _ _ => rms_nonneg _).mono ?_
      filter_upwards [eventually_gt_atTop 0] with n hn z
      rw [rms_fin_one, S.out_eq]
      exact Setup.abs_dstep_out_le hS.depth hμ (rate_nonneg _ _ _) (layerRms_le_rate hn _ _ _) _

/-- The output-change probe is the absolute change of the output. -/
lemma probe_change_out (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.probe p (.change .out) n z = |S.f1 p z - S.f0 p z| :=
  rms_fin_one _

theorem stable_xstar (hS : Hyp S) : S.Stable (xstar k) :=
  stable_of_step S hS (bigOP_step S hS (xstar k))

end TensorEngine.Soundness
