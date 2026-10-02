/- Degree p > 1 test functions (round 4): from degree 1 to degree p by empirical uniform integrability.

   `convDeg_of_tailUI`: if the averages of every degree-1 pseudo-Lipschitz test function of a width-indexed array G
   converge in probability to the Gaussian expectation under a pseudo-Lipschitz row map Z, and the (p+1)-th powers of
   the row norms of G are empirically uniformly integrable in probability (`TailUI`), then so do the averages of
   every degree-p test function. The converse holds too (`tailUI_of_convDeg`): degree-p convergence for all f
   gives TailUI, so for such arrays "degree-p averages converge" and "TailUI (p+1)" are equivalent.

   Proof of the upgrade: f = f ∘ clip_R + (f − f ∘ clip_R). The first is Lipschitz, hence degree 1 (hypothesis);
   the second lives in the tail beyond R of ‖u‖^(p+1) (`tail_bound`): empirically by TailUI, and under the limit
   row map because ‖Z‖^(p+1) is integrable (dominated convergence). -/
import TensorEngine.Proofs.StableDegree.Transfer
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)

variable {M k j : ℕ}

/-- ‖u‖^(q+1) is pseudo-Lipschitz of degree q (constant q + 1), sup norm. -/
lemma pseudoLipschitz_normPow (q : ℕ) : PseudoLipschitz (fun u : Fin k → ℝ => ‖u‖ ^ (q + 1)) (q + 1) q := by
  intro u u'
  have h := abs_pow_sub_pow_le ‖u‖ ‖u'‖ (q + 1)
  simp only [Nat.add_sub_cancel] at h
  have hd : |‖u‖ - ‖u'‖| ≤ ‖u - u'‖ := abs_norm_sub_norm_le u u'
  have hm : max |‖u‖| |‖u'‖| ≤ 1 + ‖u‖ + ‖u'‖ := by
    rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (norm_nonneg _)]
    exact max_le (by linarith [norm_nonneg u']) (by linarith [norm_nonneg u])
  calc |‖u‖ ^ (q + 1) - ‖u'‖ ^ (q + 1)|
      ≤ |‖u‖ - ‖u'‖| * ↑(q + 1) * max |‖u‖| |‖u'‖| ^ q := h
    _ ≤ ‖u - u'‖ * ↑(q + 1) * (1 + ‖u‖ + ‖u'‖) ^ q := by
        gcongr
    _ = (↑q + 1) * (1 + ‖u‖ + ‖u'‖) ^ q * ‖u - u'‖ := by push_cast; ring

/-! ### The limit row map -/

section Limit

variable {Z : (Fin j → ℝ) → Fin k → ℝ}

/-- A pseudo-Lipschitz function of a row map with pseudo-Lipschitz coordinates is pseudo-Lipschitz. -/
lemma pl_comp_Z (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p)
    {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (fun ξ => f (Z ξ)) L' p' := by
  have h := LocPL.comp_pl hf (θ₀ := (0 : ℝ)) (K := j) (F := fun c (_ : ℝ) ξ => Z ξ c) fun c => by
    obtain ⟨Lc, pc, hc⟩ := hZ c
    exact LocPL.of_pl hc
  exact h.pl_at

lemma continuous_Z (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p) : Continuous Z :=
  continuous_pi fun c => (hZ c).choose_spec.choose_spec.continuous

lemma integrable_comp_Z (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p)
    {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    Integrable (fun ξ => f (Z ξ)) (stdPi j) := by
  obtain ⟨L', p', h⟩ := pl_comp_Z hZ hf
  exact Limits.integrable_pi_gaussian h (fun _ => 1)

lemma integrable_normPow_Z (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p) (q : ℕ) :
    Integrable (fun ξ => ‖Z ξ‖ ^ (q + 1)) (stdPi j) :=
  integrable_comp_Z hZ (pseudoLipschitz_normPow (k := k) q)

/-- The tail integrand ‖Z‖^q 1{‖Z‖ > R}. -/
def tailInt (Z : (Fin j → ℝ) → Fin k → ℝ) (q : ℕ) (R : ℝ) (ξ : Fin j → ℝ) : ℝ :=
  if R < ‖Z ξ‖ then ‖Z ξ‖ ^ (q + 1) else 0

lemma measurable_tailInt (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p) (q : ℕ) (R : ℝ) :
    Measurable (tailInt Z q R) := by
  have hm : Measurable fun ξ => ‖Z ξ‖ := (continuous_Z hZ).norm.measurable
  exact Measurable.ite (measurableSet_lt measurable_const hm) (hm.pow_const _) measurable_const

lemma tailInt_nonneg (q : ℕ) (R : ℝ) (ξ : Fin j → ℝ) : 0 ≤ tailInt Z q R ξ := by
  unfold tailInt
  split_ifs <;> positivity

lemma tailInt_le (q : ℕ) (R : ℝ) (ξ : Fin j → ℝ) : tailInt Z q R ξ ≤ ‖Z ξ‖ ^ (q + 1) := by
  unfold tailInt
  split_ifs
  · exact le_rfl
  · positivity

lemma integrable_tailInt (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p) (q : ℕ) (R : ℝ) :
    Integrable (tailInt Z q R) (stdPi j) := by
  refine Integrable.mono' (integrable_normPow_Z hZ q) (measurable_tailInt hZ q R).aestronglyMeasurable
    (Eventually.of_forall fun ξ => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (tailInt_nonneg q R ξ)]
  exact tailInt_le q R ξ

/-- The limit tail E ‖Z‖^q 1{‖Z‖ > R} → 0 as R → ∞ (dominated convergence). -/
lemma tendsto_tailInt (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p) (q : ℕ) :
    Tendsto (fun R : ℝ => ∫ ξ, tailInt Z q R ξ ∂(stdPi j)) atTop (𝓝 0) := by
  have h := tendsto_integral_filter_of_dominated_convergence (μ := stdPi j) (l := atTop)
    (F := fun (R : ℝ) ξ => tailInt Z q R ξ) (f := fun _ => (0 : ℝ)) (fun ξ => ‖Z ξ‖ ^ (q + 1))
    (Eventually.of_forall fun R => (measurable_tailInt hZ q R).aestronglyMeasurable)
    (Eventually.of_forall fun R => Eventually.of_forall fun ξ => by
      rw [Real.norm_eq_abs, abs_of_nonneg (tailInt_nonneg q R ξ)]
      exact tailInt_le q R ξ)
    (integrable_normPow_Z hZ q)
    (Eventually.of_forall fun ξ => by
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_ge_atTop ‖Z ξ‖] with R hR
      unfold tailInt
      exact (if_neg (not_lt.2 hR)).symm)
  simpa using h

end Limit

/-! ### The upgrade -/

lemma abs_sub_le_three (X Y W V : ℝ) : |X - V| ≤ |X - Y| + |Y - W| + |W - V| := by
  calc |X - V| = |(X - Y) + (Y - W) + (W - V)| := by congr 1; ring
    _ ≤ |(X - Y) + (Y - W)| + |W - V| := abs_add_le _ _
    _ ≤ |X - Y| + |Y - W| + |W - V| := by
        have := abs_add_le (X - Y) (Y - W)
        linarith

variable {Z : (Fin j → ℝ) → Fin k → ℝ} {G : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ}

/-- **Degree 1 plus weak empirical uniform integrability of the (p+1)-th powers gives degree p.** -/
theorem convDeg_of_weakTailUI (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p)
    (h1 : ConvDeg 1 G Z) (p : ℕ) (hUI : WeakTailUI (p + 1) G) : ConvDeg p G Z := by
  intro f L hf ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  set c : ℝ := |L| * 3 ^ p with hc
  have hc0 : 0 ≤ c := by positivity
  set η : ℝ := ε / (4 * (c + 1)) with hη
  have hη0 : 0 < η := by positivity
  obtain ⟨R1, hR1⟩ := hUI η hη0 (δ / 2) (ENNReal.half_pos hδ.ne')
  -- the limit tail is small beyond some level
  have hlim := (tendsto_tailInt hZ p).eventually (gt_mem_nhds (show (0 : ℝ) < η by exact hη0))
  obtain ⟨R2, hR2⟩ := eventually_atTop.1 hlim
  set R : ℝ := max 1 (max R1 R2) with hRdef
  have hR1' : 1 ≤ R := le_max_left _ _
  have hR0 : 0 ≤ R := by linarith
  have hRq : R ≤ R ^ (p + 1) := le_self_pow₀ hR1' (Nat.succ_ne_zero p)
  have hRG : R1 ≤ R ^ (p + 1) := ((le_max_left _ _).trans (le_max_right _ _)).trans hRq
  have hR2R : R2 ≤ R := (le_max_right _ _).trans (le_max_right _ _)
  have hlimR : ∫ ξ, tailInt Z p R ξ ∂(stdPi j) < η := hR2 R hR2R
  have hA := ENNReal.tendsto_nhds_zero.1
    (h1 (fun u => f (clip R u)) _ (pseudoLipschitz_clip hf hR0) (ε / 2) (by positivity)) (δ / 2)
    (ENNReal.half_pos hδ.ne')
  have hB : ∀ᶠ n in atTop, matsLaw M n {Ws | η ≤ tailPow (p + 1) (R ^ (p + 1)) (G n Ws)} ≤ δ / 2 := by
    filter_upwards [hR1] with n hn
    refine (measure_mono fun Ws (hw : η ≤ tailPow (p + 1) (R ^ (p + 1)) (G n Ws)) => ?_).trans hn
    exact (show η ≤ tailPow (p + 1) R1 (G n Ws) from hw.trans (tailPow_anti (p + 1) hRG _))
  filter_upwards [hA, hB] with n hAn hBn
  refine (measure_mono (t := {Ws | ε / 2 ≤ |(∑ i, f (clip R (G n Ws i))) / n
      - ∫ ξ, f (clip R (Z ξ)) ∂(stdPi j)|} ∪ {Ws | η ≤ tailPow (p + 1) (R ^ (p + 1)) (G n Ws)}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hAn hBn).trans (ENNReal.add_halves δ).le))
  intro Ws hw
  have hw' : ε ≤ |(∑ i, f (G n Ws i)) / n - ∫ ξ, f (Z ξ) ∂(stdPi j)| := hw
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  obtain ⟨hcA, hcB⟩ := hcon
  -- empirical side
  have hq : p + 1 ≠ 0 := Nat.succ_ne_zero p
  have hemp : |(∑ i, f (G n Ws i)) / n - (∑ i, f (clip R (G n Ws i))) / n|
      ≤ c * tailPow (p + 1) (R ^ (p + 1)) (G n Ws) := by
    have := abs_avg_sub_le (fun i => f (G n Ws i)) (fun i => f (clip R (G n Ws i)))
      (fun i => c * (if R < ‖G n Ws i‖ then ‖G n Ws i‖ ^ (p + 1) else 0)) (fun i => by
        have h := tail_bound hf hR1' (G n Ws i)
        refine h.trans (le_of_eq ?_)
        split_ifs <;> simp [hc])
    refine this.trans (le_of_eq ?_)
    rw [tailPow_pow_eq hq hR0, ← mul_sum, mul_div_assoc]
  -- limit side
  have hfi := integrable_comp_Z hZ hf
  have hfRi := integrable_comp_Z hZ (pseudoLipschitz_clip hf hR0)
  have hlimside : |∫ ξ, f (Z ξ) ∂(stdPi j) - ∫ ξ, f (clip R (Z ξ)) ∂(stdPi j)|
      ≤ c * ∫ ξ, tailInt Z p R ξ ∂(stdPi j) := by
    rw [← integral_sub hfi hfRi, ← integral_const_mul]
    have := norm_integral_le_of_norm_le (μ := stdPi j) (f := fun ξ => f (Z ξ) - f (clip R (Z ξ)))
      ((integrable_tailInt hZ p R).const_mul c) (Eventually.of_forall fun ξ => by
        rw [Real.norm_eq_abs]
        have h := tail_bound hf hR1' (Z ξ)
        refine h.trans (le_of_eq ?_)
        unfold tailInt
        split_ifs <;> simp [hc])
    simpa [Real.norm_eq_abs] using this
  have h3 : c * ∫ ξ, tailInt Z p R ξ ∂(stdPi j) ≤ c * η := mul_le_mul_of_nonneg_left hlimR.le hc0
  have h4 : c * tailPow (p + 1) (R ^ (p + 1)) (G n Ws) ≤ c * η :=
    mul_le_mul_of_nonneg_left hcB.le hc0
  have h5 : c * η < ε / 4 := by
    have e : c * η = ε / 4 * (c / (c + 1)) := by
      rw [hη]
      field_simp
    have hlt : c / (c + 1) < 1 := by
      rw [div_lt_one (by positivity)]
      linarith
    rw [e]
    exact mul_lt_of_lt_one_right (by positivity) hlt
  have htri := abs_sub_le_three ((∑ i, f (G n Ws i)) / n) ((∑ i, f (clip R (G n Ws i))) / n)
    (∫ ξ, f (clip R (Z ξ)) ∂(stdPi j)) (∫ ξ, f (Z ξ) ∂(stdPi j))
  rw [abs_sub_comm (∫ ξ, f (clip R (Z ξ)) ∂(stdPi j)) (∫ ξ, f (Z ξ) ∂(stdPi j))] at htri
  linarith

/-- Strong uniform integrability implies the weak form. -/
lemma weakTailUI_of_tailUI {q : ℕ} (h : TailUI q G) : WeakTailUI q G := fun η hη δ hδ => by
  obtain ⟨R, hR⟩ := h η hη
  exact ⟨R, ENNReal.tendsto_nhds_zero.1 hR δ hδ⟩

/-- **Degree 1 plus empirical uniform integrability of the (p+1)-th powers gives degree p.** -/
theorem convDeg_of_tailUI (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p)
    (h1 : ConvDeg 1 G Z) (p : ℕ) (hUI : TailUI (p + 1) G) : ConvDeg p G Z :=
  convDeg_of_weakTailUI hZ h1 p (weakTailUI_of_tailUI hUI)

/-- A bounded 2q-th empirical moment gives (weak) uniform integrability of the q-th powers (Markov). -/
lemma weakTailUI_of_bdd_moment {q : ℕ}
    (hb : Stab.BddInProb (fun n Ws => (∑ i, ‖G n Ws i‖ ^ (2 * q)) / n)) : WeakTailUI q G := by
  intro η hη δ hδ
  obtain ⟨B, hB⟩ := hb δ hδ
  refine ⟨|B| / η + 1, ?_⟩
  filter_upwards [hB] with n hn
  refine (measure_mono fun Ws (hw : η ≤ tailPow q (|B| / η + 1) (G n Ws)) => ?_).trans hn
  show B < (∑ i, ‖G n Ws i‖ ^ (2 * q)) / n
  set R : ℝ := |B| / η + 1 with hR
  have hR0 : 0 < R := by positivity
  have hterm : ∀ i, (if R < ‖G n Ws i‖ ^ q then ‖G n Ws i‖ ^ q else 0) ≤ ‖G n Ws i‖ ^ (2 * q) / R := by
    intro i
    have hx0 : 0 ≤ ‖G n Ws i‖ ^ q := by positivity
    have e : ‖G n Ws i‖ ^ (2 * q) = (‖G n Ws i‖ ^ q) ^ 2 := pow_mul' _ _ _
    rw [e]
    split_ifs with h
    · rw [le_div_iff₀ hR0]
      nlinarith
    · positivity
  have h1 : tailPow q R (G n Ws) ≤ ((∑ i, ‖G n Ws i‖ ^ (2 * q)) / n) / R := by
    unfold tailPow
    have hs : (∑ i, if R < ‖G n Ws i‖ ^ q then ‖G n Ws i‖ ^ q else 0) ≤ (∑ i, ‖G n Ws i‖ ^ (2 * q)) / R := by
      rw [sum_div]
      exact sum_le_sum fun i _ => hterm i
    calc _ ≤ ((∑ i, ‖G n Ws i‖ ^ (2 * q)) / R) / n := div_le_div_of_nonneg_right hs (Nat.cast_nonneg n)
      _ = _ := by rw [div_right_comm]
  have h2 : η * R ≤ (∑ i, ‖G n Ws i‖ ^ (2 * q)) / n := by
    have := hw.trans h1
    rwa [le_div_iff₀ hR0] at this
  have hηR : η * R = |B| + η := by
    rw [hR]
    field_simp
  linarith [le_abs_self B]

/-- **Degree 1 plus a bounded 2(p+1)-th empirical moment gives degree p.** -/
theorem convDeg_of_bdd_moment (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p)
    (h1 : ConvDeg 1 G Z) (p : ℕ)
    (hb : Stab.BddInProb (fun n Ws => (∑ i, ‖G n Ws i‖ ^ (2 * (p + 1))) / n)) : ConvDeg p G Z :=
  convDeg_of_weakTailUI hZ h1 p (weakTailUI_of_bdd_moment hb)

/-! ### The converse: degree-p convergence gives uniform integrability -/

/-- u ↦ max(‖u‖^(q+1) − R^(q+1), 0) is pseudo-Lipschitz of degree q. -/
lemma pseudoLipschitz_cutoffPow (q : ℕ) (R : ℝ) :
    PseudoLipschitz (fun u : Fin k → ℝ => max (‖u‖ ^ (q + 1) - R ^ (q + 1)) 0) (q + 1) q := by
  intro u u'
  have h1 := abs_max_sub_max_le_abs (‖u‖ ^ (q + 1) - R ^ (q + 1)) (‖u'‖ ^ (q + 1) - R ^ (q + 1)) 0
  have h2 := pseudoLipschitz_normPow (k := k) q u u'
  have e : |‖u‖ ^ (q + 1) - R ^ (q + 1) - (‖u'‖ ^ (q + 1) - R ^ (q + 1))|
      = |‖u‖ ^ (q + 1) - ‖u'‖ ^ (q + 1)| := by congr 1; ring
  rw [e] at h1
  exact h1.trans h2

/-- **Degree-p convergence for every pseudo-Lipschitz f of degree p gives empirical uniform integrability of the
    (p+1)-th powers.** -/
theorem tailUI_of_convDeg (hZ : ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Z ξ c) L p)
    (p : ℕ) (hc : ConvDeg p G Z) : TailUI (p + 1) G := by
  intro η hη
  -- E max(‖Z‖^q − R^q, 0) → 0 as R → ∞ along the naturals
  have hint : ∀ R : ℝ, Integrable (fun ξ => max (‖Z ξ‖ ^ (p + 1) - R ^ (p + 1)) 0) (stdPi j) := fun R =>
    integrable_comp_Z hZ (pseudoLipschitz_cutoffPow (k := k) p R)
  have hlim : Tendsto (fun N : ℕ => ∫ ξ, max (‖Z ξ‖ ^ (p + 1) - (N : ℝ) ^ (p + 1)) 0 ∂(stdPi j)) atTop
      (𝓝 (∫ _ξ, (0 : ℝ) ∂(stdPi j))) := by
    refine tendsto_integral_of_dominated_convergence (fun ξ => ‖Z ξ‖ ^ (p + 1)) (fun N => ?_)
      (integrable_normPow_Z hZ p) (fun N => Eventually.of_forall fun ξ => ?_) (Eventually.of_forall fun ξ => ?_)
    · exact (hint N).aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
      exact max_le (by nlinarith [pow_nonneg (Nat.cast_nonneg N : (0 : ℝ) ≤ N) (p + 1)]) (by positivity)
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_ge_atTop ⌈‖Z ξ‖⌉₊] with N hN
      have h1 : ‖Z ξ‖ ≤ N := (Nat.le_ceil _).trans (Nat.cast_le.2 hN)
      rw [max_eq_right (by nlinarith [pow_le_pow_left₀ (norm_nonneg (Z ξ)) h1 (p + 1)])]
  rw [integral_zero] at hlim
  obtain ⟨N, hN⟩ : ∃ N : ℕ, (∫ ξ, max (‖Z ξ‖ ^ (p + 1) - (N : ℝ) ^ (p + 1)) 0 ∂(stdPi j)) < η / 4 :=
    (hlim.eventually (gt_mem_nhds (show (0 : ℝ) < η / 4 by positivity))).exists
  set R : ℝ := (N : ℝ) with hRdef
  set cR : ℝ := ∫ ξ, max (‖Z ξ‖ ^ (p + 1) - R ^ (p + 1)) 0 ∂(stdPi j) with hcR
  have hR0 : (0 : ℝ) ≤ R := Nat.cast_nonneg N
  refine ⟨2 * R ^ (p + 1), Stab.tendsto_measure_zero_of_subset'
    (A := fun n => {Ws | η / 4 ≤ |(∑ i, max (‖G n Ws i‖ ^ (p + 1) - R ^ (p + 1)) 0) / n - cR|})
    (fun n Ws hw => ?_) (hc _ _ (pseudoLipschitz_cutoffPow (k := k) p R) (η / 4) (by positivity))⟩
  have hw' : η ≤ tailPow (p + 1) (2 * R ^ (p + 1)) (G n Ws) := hw
  show η / 4 ≤ |(∑ i, max (‖G n Ws i‖ ^ (p + 1) - R ^ (p + 1)) 0) / n - cR|
  have hent : ∀ i, (if 2 * R ^ (p + 1) < ‖G n Ws i‖ ^ (p + 1) then ‖G n Ws i‖ ^ (p + 1) else 0)
      ≤ 2 * max (‖G n Ws i‖ ^ (p + 1) - R ^ (p + 1)) 0 := by
    intro i
    split_ifs with hi
    · have := le_max_left (‖G n Ws i‖ ^ (p + 1) - R ^ (p + 1)) 0
      linarith
    · have := le_max_right (‖G n Ws i‖ ^ (p + 1) - R ^ (p + 1)) 0
      linarith
  have hsum : tailPow (p + 1) (2 * R ^ (p + 1)) (G n Ws)
      ≤ 2 * ((∑ i, max (‖G n Ws i‖ ^ (p + 1) - R ^ (p + 1)) 0) / n) := by
    unfold tailPow
    rw [mul_div_assoc', mul_sum]
    exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => hent i) (Nat.cast_nonneg n)
  rw [le_abs]
  left
  have : cR < η / 4 := hN
  linarith

end TensorEngine.Programs.StableDeg
