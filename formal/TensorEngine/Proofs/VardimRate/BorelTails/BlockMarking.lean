import TensorEngine.Proofs.VardimRate.BorelTails.SharedBlocks

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

private lemma mark_bounds (m : ℕ) : 0 ≤ markProb m ∧ markProb m ≤ 1 := by
  unfold markProb
  refine ⟨by positivity, ?_⟩
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · norm_num
  have hm' : (1:ℝ) ≤ m := by exact_mod_cast hm
  exact div_le_one_of_le₀ (by nlinarith) (by positivity)

private def coin (m : ℕ) : Measure Bool :=
  ENNReal.ofReal (markProb m) • Measure.dirac true +
    ENNReal.ofReal (1 - markProb m) • Measure.dirac false

private instance coin_prob (m : ℕ) : IsProbabilityMeasure (coin m) := by
  constructor
  simp only [coin, Measure.add_apply, Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_add (mark_bounds m).1 (sub_nonneg.2 (mark_bounds m).2)]
  simp

private lemma coin_true (m : ℕ) : coin m {true} = ENNReal.ofReal (markProb m) := by
  simp [coin]

/-- A mark field is indexed by block level and integer half-open cell. -/
def markLaw : Measure (ℕ × ℤ → Bool) := Measure.infinitePi fun a => coin a.1

instance markLaw_prob : IsProbabilityMeasure markLaw := by
  unfold markLaw
  infer_instance

/-- The test set is the union of the marked dyadic cells from levels m ≥ 2. -/
def markedSet (d : ℕ → ℕ) (B : ℕ × ℤ → Bool) : Set ℝ :=
  {x | ∃ m ≥ 2, B (m, ⌊(2 : ℝ)^d m * x⌋) = true}

/-- On distinct cells the candidate successes are independent, each of probability p_m^m. -/
lemma block_mark_miss (f : ℝ → ℝ) (d : ℕ → ℕ) (m : ℕ) (hm : 2 ≤ m)
    (E : ℕ → Fin 2 → ℝ)
    (hd : Function.Injective (fun a => ⌊(2 : ℝ)^d m * blockPoints f m E a⌋)) :
    markLaw {B | ¬ ∃ a : Fin (blockSize m), ∀ i : Fin m,
      B (m, ⌊(2 : ℝ)^d m * blockPoints f m E (a, i)⌋) = true} ≤
      ENNReal.ofReal (Real.exp (-(m : ℝ)^2)) := by
  let c := fun p : Fin (blockSize m) × Fin m =>
    (m, ⌊(2 : ℝ)^d m * blockPoints f m E p⌋)
  let F := fun B : ℕ × ℤ → Bool => fun a i => B (c (a,i))
  let V := Set.pi (Set.univ : Set (Fin m)) (fun _ => ({true} : Set Bool))
  let W := Set.pi (Set.univ : Set (Fin (blockSize m))) (fun _ => Vᶜ)
  have hc : Function.Injective c := fun _ _ he => hd (congrArg Prod.snd he)
  have hlaw : markLaw.map F = Measure.pi fun _ : Fin (blockSize m) =>
      Measure.pi fun _ : Fin m => coin m := by
    change markLaw.map ((MeasurableEquiv.curry _ _ Bool) ∘ (fun B p => B (c p))) = _
    rw [← Measure.map_map (by fun_prop) (by fun_prop), markLaw,
      Measure.map_infinitePi_infinitePi_of_inj hc]
    simpa only [Measure.infinitePi_eq_pi] using
      Measure.infinitePi_map_curry (fun (_ : Fin (blockSize m)) (_ : Fin m) => coin m)
  have hV : MeasurableSet V := .univ_pi fun _ => measurableSet_singleton _
  have hW : MeasurableSet W := .univ_pi fun _ => hV.compl
  have he : {B | ¬ ∃ a : Fin (blockSize m), ∀ i : Fin m, B (c (a,i)) = true} = F ⁻¹' W := by
    ext B
    simp [F, W, V, Set.mem_pi]
  rw [he, ← Measure.map_apply (by
      unfold F
      fun_prop) hW, hlaw, Measure.pi_pi]
  simp only [prob_compl_eq_one_sub hV, V, Measure.pi_pi, coin_true, Finset.prod_const,
    Finset.card_univ, Fintype.card_fin]
  have hm₀ : 0 < m := by omega
  have hp : 0 < markProb m := by
    unfold markProb
    positivity
  let p := markProb m ^ m
  have hsize : (m:ℝ)^2 ≤ blockSize m * p := (div_le_iff₀ (by
      unfold p
      positivity)).1
    (Nat.le_ceil ((m : ℝ)^2 / p))
  rw [← ENNReal.ofReal_pow hp.le, ← ENNReal.ofReal_one, ← ENNReal.ofReal_sub _ (pow_nonneg hp.le m),
    ← ENNReal.ofReal_pow (sub_nonneg.2 (pow_le_one₀ hp.le (mark_bounds m).2))]
  apply ENNReal.ofReal_le_ofReal
  calc
    (1 - p) ^ blockSize m ≤ Real.exp (-p) ^ blockSize m :=
      pow_le_pow_left₀ (sub_nonneg.2 (pow_le_one₀ hp.le (mark_bounds m).2))
        (by linarith [Real.add_one_le_exp (-p)]) _
    _ ≤ _ := by
      rw [← Real.exp_nat_mul]
      exact Real.exp_le_exp.2 (by linarith)

private lemma measurable_mark {Ω : Type} [MeasurableSpace Ω] {B : Ω → ℕ × ℤ → Bool}
    (hB : Measurable B) {x : Ω → ℝ} (hx : Measurable x) (m l : ℕ) :
    MeasurableSet {w | B w (m, ⌊(2 : ℝ)^l * x w⌋) = true} := by
  have h : Measurable (fun z : (ℕ × ℤ → Bool) × ℤ => z.1 (m,z.2)) :=
    measurable_from_prod_countable_left fun j => measurable_pi_apply (m,j)
  exact measurableSet_eq_fun
    (h.comp (hB.prodMk (measurable_const.mul hx).floor)) measurable_const

private lemma marked_measurable (d : ℕ → ℕ) :
    MeasurableSet {w : (ℕ × ℤ → Bool) × ℝ | w.2 ∈ markedSet d w.1} := by
  change MeasurableSet {w : (ℕ × ℤ → Bool) × ℝ | ∃ m ≥ 2, w.1 (m, ⌊(2:ℝ)^d m * w.2⌋) = true}
  simp only [Set.ofPred_exists, Set.ofPred_and]
  exact MeasurableSet.iUnion fun m => (MeasurableSet.const (m ≥ 2)).inter
    (measurable_mark measurable_fst measurable_snd m (d m))

/-- Tonelli bounds expected population mass by the sum of the marking probabilities. -/
lemma marked_mass (d : ℕ → ℕ) (μ : Measure ℝ) [IsProbabilityMeasure μ] :
    (∫⁻ B, μ (markedSet d B) ∂markLaw) ≤ ∑' m, ENNReal.ofReal (markProb (m + 2)) := by
  have h := marked_measurable d
  change (∫⁻ B, μ (Prod.mk B ⁻¹' {w : (ℕ × ℤ → Bool) × ℝ | w.2 ∈ markedSet d w.1}) ∂markLaw) ≤ _
  rw [← Measure.prod_apply h, Measure.prod_apply_symm h]
  refine le_trans (b := ∫⁻ _ : ℝ, ∑' m, ENNReal.ofReal (markProb (m+2)) ∂μ)
    (lintegral_mono fun x => ?_) (by simp)
  let s := fun m : ℕ => {B : ℕ × ℤ → Bool | B (m, ⌊(2:ℝ)^d m * x⌋) = true}
  refine le_trans (measure_mono (t := ⋃ m, s (m+2)) ?_) ((measure_iUnion_le _).trans ?_)
  · rintro B ⟨m, hm, hB⟩
    exact Set.mem_iUnion.2 ⟨m-2, by
      rw [Nat.sub_add_cancel hm]
      exact hB⟩
  · refine ENNReal.tsum_le_tsum fun m => ?_
    let i := (m+2, ⌊(2:ℝ)^d (m+2) * x⌋)
    change markLaw ((fun B => B i) ⁻¹' {true}) ≤ _
    rw [← Measure.map_apply (measurable_pi_apply i) (measurableSet_singleton _), markLaw,
      Measure.infinitePi_map_eval, coin_true]

private lemma mark_sum : (∑' m, ENNReal.ofReal (markProb (m+2))) < 1 / 4 := by
  let r := fun m : ℕ => 1 / (100 * ((m:ℝ)+1))
  refine lt_of_le_of_lt (b := ENNReal.ofReal (1 / 100)) ?_ (by
    rw [ENNReal.ofReal_div_of_pos (by norm_num)]
    norm_num)
  rw [ENNReal.tsum_eq_iSup_nat]
  refine iSup_le fun n => ?_
  rw [← ENNReal.ofReal_sum_of_nonneg (fun i _ => (mark_bounds _).1)]
  apply ENNReal.ofReal_le_ofReal
  calc
    _ ≤ ∑ m ∈ Finset.range n, (r m - r (m+1)) := by
      refine Finset.sum_le_sum fun m _ => ?_
      unfold r markProb
      push_cast
      field_simp
      nlinarith
    _ ≤ _ := by
      rw [Finset.sum_range_sub']
      exact (sub_le_self _ (by
          unfold r
          positivity)).trans (by norm_num [r])

private def miss (f : ℝ → ℝ) (d : ℕ → ℕ) (m : ℕ) :
    Set ((ℕ × ℤ → Bool) × (ℕ → Fin 2 → ℝ)) :=
  {z | ¬ ∃ a : Fin (blockSize m), ∀ i : Fin m,
    z.1 (m, ⌊(2 : ℝ)^d m * blockPoints f m z.2 (a,i)⌋) = true}

private lemma joint_bound (f : ℝ → ℝ) (hf : Measurable f) (d : ℕ → ℕ)
    (m : ℕ) (hm : 2 ≤ m) :
    markLaw.prod (Forward.sharedLaw 2) (miss f d m) ≤
      Forward.sharedLaw 2 {E | ¬ Function.Injective
        (fun a => ⌊(2:ℝ)^d m * blockPoints f m E a⌋)} + ENNReal.ofReal (Real.exp (-(m:ℝ)^2)) := by
  have hs : MeasurableSet (miss f d m) := by
    change MeasurableSet ({z : (ℕ × ℤ → Bool) × (ℕ → Fin 2 → ℝ) | ∃ a : Fin (blockSize m),
      ∀ i : Fin m, z.1 (m, ⌊(2 : ℝ)^d m * blockPoints f m z.2 (a,i)⌋) = true}ᶜ)
    apply MeasurableSet.compl
    simp only [Set.ofPred_exists, Set.ofPred_forall]
    exact MeasurableSet.iUnion fun a => MeasurableSet.iInter fun i =>
      measurable_mark measurable_fst ((measurable_blockPoints hf m (a,i)).comp measurable_snd) m (d m)
  let s := {E | ¬ Function.Injective (fun a => ⌊(2:ℝ)^d m * blockPoints f m E a⌋)}
  have hms : MeasurableSet s := measurable_collisions _ fun a =>
    (measurable_const.mul (measurable_blockPoints hf m a)).floor
  rw [Measure.prod_apply_symm hs]
  refine le_trans (b := ∫⁻ E, s.indicator 1 E + ENNReal.ofReal (Real.exp (-(m:ℝ)^2))
    ∂Forward.sharedLaw 2) (lintegral_mono fun E => ?_) ?_
  · by_cases he : E ∈ s
    · rw [Set.indicator_of_mem he]
      exact prob_le_one.trans (le_add_right le_rfl)
    · exact (block_mark_miss f d m hm E (not_not.mp he)).trans (le_add_left le_rfl)
  · rw [lintegral_add_right _ measurable_const, lintegral_indicator_one hms]
    simp [s]

private lemma size_lower (m : ℕ) (hm : 2 ≤ m) : m ≤ blockSize m := by
  have hm' : (2:ℝ) ≤ m := by exact_mod_cast hm
  have hp : 0 < markProb m := by
    have : 0 < m := by omega
    unfold markProb
    positivity
  apply Nat.cast_le (α := ℝ) |>.mp
  refine le_trans ?_ (Nat.le_ceil ((m:ℝ)^2 / markProb m ^ m))
  exact (le_div_iff₀ (by positivity)).2
    ((mul_le_of_le_one_right (Nat.cast_nonneg _) (pow_le_one₀ hp.le (mark_bounds m).2)).trans
      (by nlinarith))

private lemma geom_finite {q : ℝ≥0∞} (hq : q < 1) : (∑' m : ℕ, q^m) ≠ ∞ := by
  rw [ENNReal.tsum_geometric]
  exact ENNReal.inv_ne_top.mpr (tsub_pos_of_lt hq).ne'

/-- Borel–Cantelli on the joint space, then Fubini and Markov, fix one deterministic marking. -/
lemma extract_marking (f : ℝ → ℝ) (hf : Measurable f) (q : ℝ≥0∞) (hq : q < 1)
    (hsep : ∀ m ≥ 2, Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} ≤ q ^ blockSize m) :
    ∃ A : Set ℝ, MeasurableSet A ∧ gaussianReal 0 (sharedVariance f) A ≤ 1 / 4 ∧
      ∀ᵐ E ∂Forward.sharedLaw 2, ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
        ∀ i : Fin m, blockPoints f m E (a, i) ∈ A := by
  choose d hd using dyadic_separation f hf
  let μ := gaussianReal 0 (sharedVariance f)
  let ν := markLaw.prod (Forward.sharedLaw 2)
  let b := ENNReal.ofReal (Real.exp (-1))
  have hb : b < 1 := ENNReal.ofReal_lt_one.mpr (Real.exp_lt_one_iff.mpr (by norm_num))
  have hbound (n : ℕ) : ν (miss f d (n+2)) ≤ q^n + (1/2 : ℝ≥0∞)^n + b^n := by
    let m := n+2
    have hm : 2 ≤ m := by omega
    refine (joint_bound f hf d m hm).trans (add_le_add ((hd m).trans
      (add_le_add ((hsep m hm).trans ?_) ?_)) ?_)
    · exact pow_le_pow_of_le_one zero_le hq.le ((Nat.le_add_right n 2).trans (size_lower m hm))
    · rw [ENNReal.ofReal_pow (by norm_num), ENNReal.ofReal_div_of_pos (by norm_num),
        ENNReal.ofReal_one, ENNReal.ofReal_ofNat]
      exact pow_le_pow_of_le_one zero_le (by norm_num : (1/2:ℝ≥0∞) ≤ 1) (Nat.le_add_right n 2)
    · unfold b
      rw [← ENNReal.ofReal_pow (Real.exp_pos _).le, ← Real.exp_nat_mul]
      apply ENNReal.ofReal_le_ofReal
      apply Real.exp_le_exp.2
      unfold m
      push_cast
      nlinarith
  have hfin : (∑' n, ν (miss f d (n+2))) ≠ ∞ := by
    refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum hbound)
    rw [ENNReal.tsum_add, ENNReal.tsum_add]
    exact ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2
      ⟨geom_finite hq, geom_finite (by norm_num)⟩, geom_finite hb⟩
  have hgood := Measure.ae_ae_of_ae_prod (MeasureTheory.ae_eventually_notMem
    (μ := ν) (s := fun n => miss f d (n+2)) hfin)
  have he : ∃ B, μ (markedSet d B) ≤ 1 / 4 ∧
      ∀ᵐ E ∂Forward.sharedLaw 2, ∀ᶠ n in atTop, (B,E) ∉ miss f d (n+2) := by
    by_contra h
    have hle : (∫⁻ _ : ℕ × ℤ → Bool, (1/4:ℝ≥0∞) ∂markLaw) ≤
        ∫⁻ B, μ (markedSet d B) ∂markLaw := by
      refine lintegral_mono_ae ?_
      filter_upwards [hgood] with B hB
      exact le_of_not_gt fun hlt => h ⟨B,hlt.le,hB⟩
    simp only [lintegral_const, measure_univ, mul_one] at hle
    exact mark_sum.not_ge (hle.trans (marked_mass d μ))
  obtain ⟨B,hB,hE⟩ := he
  refine ⟨markedSet d B, measurable_prodMk_left (marked_measurable d), hB, ?_⟩
  filter_upwards [hE] with E he
  obtain ⟨N,hN⟩ := eventually_atTop.1 he
  filter_upwards [eventually_ge_atTop (N+2)] with m hm
  have ht := hN (m-2) (by omega)
  rw [Nat.sub_add_cancel (by omega : 2 ≤ m)] at ht
  obtain ⟨a, ha⟩ := not_not.mp ht
  exact ⟨a, fun i => ⟨m, by omega, ha i⟩⟩

end TensorEngine.VardimReal.BorelTails
