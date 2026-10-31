/- x* is executed-stable at every depth: the init pre-activations, the backprop vectors and the one-step changes
   are O_P(1) (hidden weights have operator norm O(1) after the 1/√n scaling, normalised steps have O(1) Frobenius
   gain), the init output tends to 0, and every weight's local action is O_P(1). -/
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.Rates
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.StableBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP tight_const)

section WP5

variable {k d : ℕ} (S : Setup k d)

/-- Tightness from a pointwise bound that holds off a vanishing set. -/
private lemma tight_of_le_on {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X Y : ∀ n, Ω n → ℝ} {P : ∀ n, Ω n → Prop} (hX : Tight μ X)
    (hP : Tendsto (fun n => μ n {ω | ¬P n ω}) atTop (𝓝 0)) (h : ∀ n ω, P n ω → Y n ω ≤ X n ω) :
    Tight μ Y :=
  tight_of_bad hX (tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hP (fun _ => zero_le)
    fun n => measure_mono fun ω hω => by
      by_contra hc
      exact absurd (h n ω (not_not.1 hc)) (not_le.2 hω))

private lemma nat_mul_rpow_neg_one_le (n : ℕ) : (n : ℝ) * (n : ℝ) ^ (-1 : ℝ) ≤ 1 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · rw [Real.rpow_neg_one, mul_inv_cancel₀ (Nat.cast_pos.2 hn).ne']

private lemma rms_zero_of_ge {p : Coord k → ℝ} {n : ℕ} (z : Par k d n → ℝ) {m : ℕ} (hm : ¬m < k - 1) :
    rms (S.hInit p z (m + 1)) = 0 ∧ rms (fun i => S.hStep p z (m + 1) i - S.hInit p z (m + 1) i) = 0 := by
  simp [Setup.hInit, Setup.hStep, S.pre_succ_of_ge _ _ hm, rms]

section Helpers

variable {S} {p : Coord k → ℝ}
  (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ))

include hp in
/-- The init pre-activations are O_P(1) when the non-readout init exponents are x*'s. -/
private lemma tight_hInit (hS : Hyp S) (m : ℕ) : Tight (law k d) fun _ z => rms (S.hInit p z m) := by
  obtain ⟨L, hL⟩ := hS.lip
  induction m with
  | zero =>
    exact ((tight_of_cvP (cvP_rms_in (k := k) S.x)).const_mul (hS.consts (0, .sigma)).le).mono
      (Eventually.of_forall fun n z => (S.rms_hInit_zero hp hS z).le)
  | succ m ih =>
    by_cases hm : m < k - 1
    · have hc := (hS.consts (hidL ⟨m, hm⟩, .sigma)).le
      exact tight_of_le_on (ih.const_mul (a := 8 * S.c (hidL ⟨m, hm⟩, .sigma) * L) (mul_nonneg (mul_nonneg (by norm_num) hc) L.2))
        (P := fun n z => Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n) 8)
        (opNorm_hidden ⟨m, hm⟩) fun n z hop => S.rms_hInit_succ_le hp hS hL z hm hop
    · exact (tight_const 0).mono (Eventually.of_forall fun n z => ((rms_zero_of_ge S z hm).1).le)

include hp in
/-- The one-step changes of the pre-activations are O_P(1) when the non-readout exponents are x*'s. -/
private lemma tight_change (hS : Hyp S) (m : ℕ) :
    Tight (law k d) fun _ z => rms fun i => S.hStep p z m i - S.hInit p z m i := by
  obtain ⟨L, hL⟩ := hS.lip
  induction m with
  | zero =>
    exact (tight_const (S.c (0, .mu) * d * rms S.x)).mono
      (Eventually.of_forall fun n z => S.rms_change_zero_le hp hS z)
  | succ m ih =>
    by_cases hm : m < k - 1
    · have hμ := (hS.consts (hidL ⟨m, hm⟩, .mu)).le
      have hσ := (hS.consts (hidL ⟨m, hm⟩, .sigma)).le
      refine tight_of_le_on
        (((tight_hInit hp hS m).const_mul (a := S.c (hidL ⟨m, hm⟩, .mu) * L) (mul_nonneg hμ L.2)).add
          (ih.const_mul (a := L * (S.c (hidL ⟨m, hm⟩, .mu) + 8 * S.c (hidL ⟨m, hm⟩, .sigma)))
            (mul_nonneg L.2 (add_nonneg hμ (mul_nonneg (by norm_num) hσ)))))
        (P := fun n z => Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (⟨m, hm⟩, i, j))) / Real.sqrt n) 8)
        (opNorm_hidden ⟨m, hm⟩) fun n z hop => S.rms_change_succ_le hp hS hL z hm hop
    · exact (tight_const 0).mono (Eventually.of_forall fun n z => ((rms_zero_of_ge S z hm).2).le)

omit hp in
/-- Backprop's size: `n · rms(∂f/∂h)` at distance `r` from the readout is O_P(1) at x*. -/
private lemma tight_bpR (hS : Hyp S) (r : ℕ) :
    Tight (law k d) fun n z => n * rms (S.bpR (S.init (xstar k) z) r) := by
  obtain ⟨L, hL⟩ := hS.lip
  have hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, xstar k (l, κ) = xstar k (l, κ) := fun _ _ _ => rfl
  induction r with
  | zero =>
    refine ((tight_of_cvP (cvP_rms_out (k := k) (d := d))).const_mul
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
        (opNorm_hidden ⟨k - 2 - r, hm⟩) fun n z hop => ?_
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

include hp in
/-- A hidden weight's local action ΔW·u(θ₀) is O_P(1). -/
private lemma tight_action_pre (hS : Hyp S) {l : ℕ} (hl : l < k) :
    Tight (law k d) fun _ z => rms (S.pre (S.step p (S.init p z)) (S.init p z) l) := by
  obtain ⟨L, hL⟩ := hS.lip
  cases l with
  | zero =>
    refine (tight_const (S.c (0, .mu) * d * rms S.x)).mono ?_
    filter_upwards [eventually_gt_atTop 0] with n hn z
    rw [S.pre_zero]
    exact S.rms_dstep_in_le hp hS hn _ _
  | succ m =>
    have hm : m < k - 1 := by omega
    refine (((tight_hInit hp hS m).const_mul (a := S.c (hidL ⟨m, hm⟩, .mu) * L)
      (mul_nonneg (hS.consts _).le L.2))).mono ?_
    filter_upwards [eventually_gt_atTop 0] with n hn z
    rw [S.pre_succ _ _ hm]
    refine (S.rms_dstep_hid_le hp hS hn _ ⟨m, hm⟩ _).trans ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (S.rms_phi_le hS hL _) (hS.consts _).le

end Helpers

lemma bigOP_hInit (hS : Hyp S) (m : ℕ) : BigOP (law k d) (fun _ z => rms (S.hInit (xstar k) z m)) 0 :=
  bigOP_zero_iff.2 (tight_hInit (fun _ _ _ => rfl) hS m)

lemma bigOP_bp (hS : Hyp S) (m : ℕ) : BigOP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) m)) 0 :=
  bigOP_zero_iff.2 (tight_bpR hS (k - 1 - m))

/-- The non-readout changes are O_P(1) whatever the readout's exponents. -/
lemma bigOP_change (hS : Hyp S) {p : Coord k → ℝ}
    (hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ)) (m : ℕ) :
    BigOP (law k d) (fun _ z => rms fun i => S.hStep p z m i - S.hInit p z m i) 0 :=
  bigOP_zero_iff.2 (tight_change hp hS m)

private lemma rpow_neg_one_mul_sqrt {n : ℕ} (hn : 0 < n) : (n : ℝ) ^ (-1 : ℝ) * Real.sqrt n = 1 / Real.sqrt n := by
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  rw [Real.rpow_neg_one]
  field_simp
  exact Real.sq_sqrt (Nat.cast_nonneg n)

lemma f0_cvP (hS : Hyp S) : CvP (law k d) (fun _ z => S.f0 (xstar k) z) 0 := by
  obtain ⟨L, hL⟩ := hS.lip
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
  obtain ⟨B, hB⟩ := ((tight_hInit (S := S) (fun _ _ _ => rfl) hS (k - 1)).const_mul (a := (L : ℝ)) L.2) (δ / 2) hδ2
  have hlarge : ∀ᶠ n : ℕ in atTop, t * S.c (Fin.last k, .sigma) * |B| / ε < Real.sqrt n :=
    (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop).eventually_gt_atTop _
  filter_upwards [hB, hlarge, eventually_gt_atTop 0] with n h1 h2 hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  have h3 := f0_tail S hS (xstar k) ht n
  rw [xstar_last_sigma hS.depth, ht2, ENNReal.ofReal_coe_nnreal] at h3
  calc law k d n {z | ε ≤ |S.f0 (xstar k) z - 0|}
      ≤ law k d n ({z | t * (S.c (Fin.last k, .sigma) * (n : ℝ) ^ (-1 : ℝ) * Real.sqrt n *
          rms (S.φ ∘ S.hInit (xstar k) z (k - 1))) < |S.f0 (xstar k) z|} ∪
          {z | B < L * rms (S.hInit (xstar k) z (k - 1))}) := by
        refine measure_mono fun z hz => ?_
        by_contra hc'
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc' hz
        obtain ⟨hz1, hz2⟩ := hc'
        have h4 := S.rms_phi_le hS hL (S.hInit (xstar k) z (k - 1))
        have h5 : S.c (Fin.last k, .sigma) * (n : ℝ) ^ (-1 : ℝ) * Real.sqrt n *
            rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) ≤ S.c (Fin.last k, .sigma) * (1 / Real.sqrt n) * |B| := by
          rw [mul_assoc (S.c _) _ (Real.sqrt n), rpow_neg_one_mul_sqrt hn]
          exact mul_le_mul_of_nonneg_left (h4.trans (hz2.trans (le_abs_self B)))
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

private lemma probe_init_out (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.probe p (.init .out) n z = |S.f0 p z| :=
  rms_fin_one _

private lemma probe_change_out (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.probe p (.change .out) n z = |S.f1 p z - S.f0 p z| :=
  rms_fin_one _

private lemma probe_action_pre (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) {l : Fin (k + 1)} (hl : l.val < k) :
    S.probe p (.action l) n z = rms (S.pre (S.step p (S.init p z)) (S.init p z) l) := by
  simp [Setup.probe, Setup.probeAt, hl]

private lemma probe_action_out (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.probe p (.action (Fin.last k)) n z =
      |∑ j, S.step p (S.init p z) (.inr (.inr j)) * S.φ (S.hInit p z (k - 1) j)| := by
  simp only [Setup.probe, Setup.probeAt, Fin.val_last, lt_irrefl, ite_false, add_sub_cancel_left]
  rw [rms_fin_one, S.out_eq]
  rfl

theorem stable_xstar (hS : Hyp S) : S.Stable (xstar k) := by
  obtain ⟨L, hL⟩ := hS.lip
  have hp : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, xstar k (l, κ) = xstar k (l, κ) := fun _ _ _ => rfl
  have hH := tight_hInit (S := S) hp hS
  have hD := tight_change (S := S) hp hS
  intro q
  rw [bigOP_zero_iff]
  rcases q with (t | t | l)
  · rcases t with (m | m | _)
    · exact hH m
    · exact ((hH m).const_mul L.2).mono (Eventually.of_forall fun n z => S.rms_phi_le hS hL _)
    · refine (tight_of_cvP ((f0_cvP S hS).comp abs continuous_abs.continuousAt)).mono
        (Eventually.of_forall fun n z => (probe_init_out S _ z).le)
  · rcases t with (m | m | _)
    · exact hD m
    · exact ((hD m).const_mul L.2).mono (Eventually.of_forall fun n z => S.rms_phi_sub_le hL _ _)
    · have hX1 := (((hH (k - 1)).add (hD (k - 1))).const_mul L.2).const_mul (hS.consts (Fin.last k, .mu)).le
      have hX2 := Tight.mul ((tight_of_cvP (cvP_rms_out (k := k) (d := d))).const_mul
        (hS.consts (Fin.last k, .sigma)).le) ((hD (k - 1)).const_mul L.2)
        fun n z => mul_nonneg L.2 (rms_nonneg _)
      refine (hX1.add hX2).mono (Eventually.of_forall fun n z => ?_)
      rw [probe_change_out]
      exact S.abs_f1_sub_f0_le hS hL (xstar_last_sigma hS.depth) (xstar_last_mu hS.depth) z
  · by_cases hl : l.val < k
    · exact (tight_action_pre hp hS hl).mono
        (Eventually.of_forall fun n z => (probe_action_pre S _ z hl).le)
    · have hl' : l = Fin.last k := by
        have := l.isLt
        exact Fin.ext (by rw [Fin.val_last]; omega)
      subst hl'
      refine ((hH (k - 1)).const_mul (a := S.c (Fin.last k, .mu) * L)
        (mul_nonneg (hS.consts _).le L.2)).mono (Eventually.of_forall fun n z => ?_)
      rw [probe_action_out]
      refine (S.abs_dstep_out_le (p := xstar k) hS (xstar_last_mu hS.depth) (S.init (xstar k) z) _).trans ?_
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left (S.rms_phi_le hS hL _) (hS.consts _).le

end WP5

end TensorEngine.Soundness
