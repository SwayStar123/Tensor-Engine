/- The first Adam router step at onset damping does not concentrate. -/
import TensorEngine.Proofs.CLT.NetsorCLTCvP
import TensorEngine.Proofs.CLT.VectorDelta
import TensorEngine.Proofs.TopKLimit.FreshReadoutClt
import TensorEngine.Proofs.TopKLimit.MoeRouterFirstStepTie.Optimizer
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Selection

open MeasureTheory ProbabilityTheory Filter Topology Set

noncomputable section

namespace TensorEngine

open TopKLimit Programs

namespace TopKLimit.OnsetEps

private abbrev Vec := Fin 3 → ℝ
private abbrev Joint := Vec × Vec
private abbrev Input := Joint × ℝ

private def scale (n : ℕ) : ℝ := 1 / Real.sqrt n

private def ds (z : ℝ) : ℝ := Real.sigmoid z * (1 - Real.sigmoid z)

private def qRead {n : ℕ} (xs : Fin 1 → Fin 2 → ℝ) (θ : MoeW 3 n) : Vec :=
  fun e => initReadout (fun _ => 1) xs θ e 0

private def unitLinear {m n : ℕ} (W : Fin m → Fin n → ℝ) : Fin m → ℝ :=
  fun i => scale n * ∑ j, W i j

private theorem unitLinear_eq {m n : ℕ} (W : Fin m → Fin n → ℝ) :
    unitLinear W = Ops.linear (scale n) W (fun _ => 1) := by
  funext i
  simp [unitLinear, mul_comm]

private def rows {n : ℕ} (W : Fin 3 → Fin n → Fin n → ℝ) : Fin 3 → Fin n → ℝ :=
  fun e => unitLinear (W e)

private def lRead {n : ℕ} (θ : MoeW 3 n) : Vec :=
  fun e => scale n * ∑ i, rows (wW2 θ) e i * wv θ i

private def pair : Finset (Fin 3) := {0, 1}

private def score (p : Input) (e : Fin 3) := Real.sigmoid (p.2 * p.1.2 e)

private def normalizer (p : Input) := ∑ e ∈ pair, score p e

private def gradient (p : Input) :=
  ds (p.2 * p.1.2 0) / normalizer p *
    (p.1.1 0 - ∑ e ∈ pair, score p e / normalizer p * p.1.1 e)

private def frozenNext (η κ : ℝ) (p : Input) : ℝ :=
  p.2 * p.1.2 0 - η * gradient p / (|gradient p| + κ)

private def stepLogit (η κ β1 β2 : ℝ) (xs : Fin 1 → Fin 2 → ℝ) (n : ℕ)
    (θ : MoeW 3 n) (e : Fin 3) : ℝ :=
  moeLogit (fun _ => 1) (1 / (n : ℝ))
    (moeAdamRun (fun _ => 1) (fun _ => 0) Real.sigmoid ds 2 (1 / (n : ℝ)) η β1 β2
      (κ / Real.sqrt n) (fun _ _ => 1) xs (fun _ => none) θ 1).1 (xs 0) e

private theorem scale_pos {n : ℕ} (hn : 0 < n) : 0 < scale n :=
  one_div_pos.mpr (Real.sqrt_pos.2 (by exact_mod_cast hn))

private theorem scale_sq {n : ℕ} (hn : 0 < n) : scale n ^ 2 * n = 1 := by
  have hp := Real.sqrt_pos.2 (show 0 < (n : ℝ) by exact_mod_cast hn)
  rw [← Real.sq_sqrt (Nat.cast_nonneg n)]
  unfold scale
  rw [div_pow, one_pow, one_div, inv_mul_cancel₀ (pow_ne_zero _ hp.ne')]

private theorem scaledLogit {n : ℕ} (hn : 0 < n) (xs : Fin 1 → Fin 2 → ℝ)
    (θ : MoeW 3 n) (e : Fin 3) :
    moeLogit (fun _ => 1) (1 / (n : ℝ)) θ (xs 0) e = scale n * qRead xs θ e := by
  simp only [moeLogit, qRead, initReadout, moeH, mul_one, ← mul_assoc]
  change 1 / (n : ℝ) * _ = (scale n * scale n) * _
  rw [← pow_two, show scale n ^ 2 = 1 / (n : ℝ) from
    (eq_div_iff (by exact_mod_cast hn.ne')).2 (scale_sq hn)]

/-- On the fixed selected pair, the coherent gradient and onset damping share the same scale. -/
private theorem exactStep {n : ℕ} (hn : 0 < n) (η κ β1 β2 : ℝ)
    (hβ1 : β1 < 1) (hβ2 : β2 < 1) (xs : Fin 1 → Fin 2 → ℝ) (θ : MoeW 3 n)
    (hsel : moeSel (fun _ => 1) Real.sigmoid 2 (1 / (n : ℝ)) none θ (xs 0) = pair) :
    stepLogit η κ β1 β2 xs n θ 0 = frozenNext η κ ((lRead θ, qRead xs θ), scale n) := by
  let sel (b : Fin 1) := moeSel (fun _ => 1) Real.sigmoid 2 (1 / (n : ℝ)) none θ (xs b)
  let d := moeDLogit (fun _ => 1) Real.sigmoid ds (1 / (n : ℝ)) pair θ (xs 0) 0
  have hnR : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hg (i : Fin n) : (n : ℝ) *
      wQ (moeBatchGrad (fun _ => 1) (fun _ => 0) Real.sigmoid ds (1 / (n : ℝ))
        (fun _ _ => 1) xs sel θ) 0 i = d := by
    simp only [moeBatchGrad, wQ, Fin.sum_univ_one, moeGrad, moeH, one_mul, mul_one]
    rw [mul_left_comm, mul_one_div_cancel hnR, mul_one]
    unfold sel
    rw [hsel]
  change moeLogit _ _ (moeAdamStep _ _ _ _ _ η β1 β2 _ _ xs sel 0 (moeAdamInit θ)).1 _ _ = _
  rw [FirstStepTie.moeLogit_adam_eq _ _ _ _ _ _ _ _ _ _ _ _ hβ1 hβ2]
  change (1 / (n : ℝ)) * (∑ i, (wQ θ 0 i -
      η * (n * wQ (moeBatchGrad _ _ _ _ _ _ xs sel θ) 0 i) /
        (|n * wQ (moeBatchGrad _ _ _ _ _ _ xs sel θ) 0 i| + κ / Real.sqrt n)) * 1) = _
  simp only [hg, mul_one, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_sub, ← mul_assoc (1 / (n : ℝ)) (n : ℝ),
    one_div_mul_cancel hnR, one_mul]
  have hl := scaledLogit hn xs θ 0
  simp only [moeLogit, moeH, mul_one] at hl
  rw [hl]
  let p : Input := ((lRead θ, qRead xs θ), scale n)
  have hr (e : Fin 3) : (1 / (n : ℝ)) * ∑ i, wv θ i * moeU (fun _ => 1) θ (xs 0) e i =
      scale n * p.1.1 e := by
    have hs : scale n * scale n = 1 / (n : ℝ) := by
      rw [← pow_two, eq_div_iff hnR]
      exact scale_sq hn
    simp only [p, lRead, ← mul_assoc, hs]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by
      rw [mul_comm]
      congr 1
      simp only [rows, unitLinear_eq, moeU, scale]
  have hd : d = scale n * gradient p := by
    simp only [d, moeDLogit, show (0 : Fin 3) ∈ pair by simp [pair], ite_true, hr,
      scaledLogit hn, gradient, normalizer, score, p]
    simp only [moeGate, scaledLogit hn]
    have hs : (∑ e ∈ pair, (if e ∈ pair then score p e / normalizer p else 0) *
        (scale n * lRead θ e)) = ∑ e ∈ pair, score p e / normalizer p * (scale n * lRead θ e) :=
      Finset.sum_congr rfl fun e he => by simp [he]
    simp only [score, normalizer, p] at hs
    rw [hs]
    simp only [mul_left_comm _ (scale n), ← Finset.mul_sum, ← mul_sub]
  change _ - η * d / (|d| + κ / Real.sqrt n) = frozenNext η κ p
  rw [hd, abs_mul, abs_of_pos (scale_pos hn)]
  have he : κ / Real.sqrt n = scale n * κ := by
    unfold scale
    ring
  rw [he, ← mul_add, mul_left_comm η, mul_div_mul_left _ _ (scale_pos hn).ne']
  rfl

private theorem unitRows_law {m n : ℕ} (h : 0 < n ∨ m = 0) :
    (Limits.weightLaw m n).map unitLinear = stdPi m := by
  rw [show unitLinear (m := m) (n := n) = fun W => Ops.linear (scale n) W (fun _ => 1)
    from funext unitLinear_eq, Limits.map_linear_gaussian]
  rcases h with hn | rfl
  · simp [stdPi, Finset.sum_const, nsmul_eq_mul, scale_sq hn]
  · congr 1
    funext i
    exact Fin.elim0 i

private theorem rows_law (n : ℕ) :
    (expertLaw 3 n).map rows = Limits.weightLaw 3 n := by
  unfold expertLaw rows
  have hm : Measurable (unitLinear (m := n) (n := n)) := by
    unfold unitLinear
    fun_prop
  rw [Measure.pi_map_pi (fun _ => hm.aemeasurable)]
  simp_rw [unitRows_law (m := n) (n := n) (by omega), stdPi]
  rfl

private abbrev Base (n : ℕ) := (Fin 3 → Fin n → ℝ) × (Fin n → ℝ)

private def baseLaw (n : ℕ) : Measure (Base n) :=
  (Limits.weightLaw 3 n).prod (stdPi n)

private instance (n : ℕ) : IsProbabilityMeasure (baseLaw n) := by
  unfold baseLaw
  infer_instance

private theorem extract_law (n : ℕ) :
    (moeLaw 3 n).map (fun θ => ((wQ θ, wv θ), rows (wW2 θ))) =
      (baseLaw n).prod (Limits.weightLaw 3 n) := by
  let Q := Limits.weightLaw 3 n
  let W := expertLaw 3 n
  let V := stdPi n
  let U := Limits.weightLaw n 2
  have hdrop : (moeLaw 3 n).map (fun θ => (wQ θ, θ.2.2.2)) = Q.prod (W.prod V) := by
    change (U.prod (Q.prod (W.prod (W.prod V)))).map ((Prod.map id Prod.snd) ∘ Prod.snd) = _
    rw [← Measure.map_map (measurable_id.prodMap measurable_snd) measurable_snd,
      (measurePreserving_snd (μ := U)).map_eq,
      ← Measure.map_prod_map _ _ measurable_id measurable_snd, Measure.map_id,
      (measurePreserving_snd (μ := W)).map_eq]
  have hr : Measurable (rows (n := n)) := by
    unfold rows unitLinear
    fun_prop
  have hr' : Measurable ((Prod.map id rows) ∘ Prod.swap : (Fin 3 → Fin n → Fin n → ℝ) ×
      (Fin n → ℝ) → (Fin n → ℝ) × (Fin 3 → Fin n → ℝ)) :=
    (measurable_id.prodMap hr).comp measurable_swap
  have hm : Measurable (fun θ : MoeW 3 n => (wQ θ, θ.2.2.2)) := by
    unfold wQ
    fun_prop
  change (moeLaw 3 n).map (MeasurableEquiv.prodAssoc.symm ∘
    Prod.map id ((Prod.map id rows) ∘ Prod.swap) ∘ (fun θ => (wQ θ, θ.2.2.2))) = _
  rw [← Measure.map_map MeasurableEquiv.prodAssoc.symm.measurable
      ((measurable_id.prodMap hr').comp hm),
    ← Measure.map_map (measurable_id.prodMap hr') hm, hdrop,
    ← Measure.map_prod_map _ _ measurable_id hr', Measure.map_id,
    ← Measure.map_map (measurable_id.prodMap hr) measurable_swap, Measure.prod_swap,
    ← Measure.map_prod_map _ _ measurable_id hr, Measure.map_id, rows_law]
  exact (measurePreserving_prodAssoc Q V (Limits.weightLaw 3 n)).symm.map_eq

private theorem gaussField_single_eval :
    (gaussField 3 (fun _ _ : Fin 1 => 1)).map (fun (G : Fin 3 → Fin 1 → ℝ) e => G e 0) =
      stdPi 3 := by
  unfold gaussField
  simp only [Fin.sum_univ_one, one_mul]
  have h : (fun (z : Fin 3 × Fin 1 → ℝ) e (_ : Fin 1) => z (e, 0)) = fun z e j => z (e, j) := by
    funext z e j
    rw [Subsingleton.elim j 0]
  rw [h, Blocks.stdG_nested]
  unfold Limits.weightLaw
  have hm : ∀ i : Fin 3, AEMeasurable (fun G : Fin 1 → ℝ => G 0)
      (Measure.pi fun _ : Fin 1 => gaussianReal 0 1) :=
    fun _ => (measurable_pi_apply 0).aemeasurable
  rw [Measure.pi_map_pi hm]
  simp_rw [(measurePreserving_eval (fun _ : Fin 1 => gaussianReal 0 1) 0).map_eq]
  rfl

/-- The normalized member readouts and initial router logits have independent standard Gaussian limits. -/
private theorem readouts_inLaw (xs : Fin 1 → Fin 2 → ℝ) :
    InLawTo (moeLaw 3) (fun _ θ => (lRead θ, qRead xs θ)) ((stdPi 3).prod (stdPi 3)) := by
  let Y (n : ℕ) (p : Base n) : Vec := unitLinear p.1
  have hlin (n : ℕ) : Measurable (unitLinear (m := 3) (n := n)) := by
    unfold unitLinear
    fun_prop
  have hYm (n : ℕ) : Measurable (Y n) := (hlin n).comp measurable_fst
  have hY : InLawTo baseLaw Y (stdPi 3) := by
    refine ⟨fun n => (hYm n).aemeasurable, fun g hg _ => tendsto_const_nhds.congr' ?_⟩
    filter_upwards [eventually_gt_atTop 0] with n hn
    have hm : (baseLaw n).map (Y n) = stdPi 3 := by
      change ((Limits.weightLaw 3 n).prod (stdPi n)).map (unitLinear ∘ Prod.fst) = _
      rw [← Measure.map_map (hlin n) measurable_fst,
        (measurePreserving_fst (ν := stdPi n)).map_eq, unitRows_law (Or.inl hn)]
    rw [← hm, integral_map (hYm n).aemeasurable hg.aestronglyMeasurable]
  have hv : CvP (fun n => stdPi n) (fun n (v : Fin n → ℝ) => (∑ i, v i ^ 2) / n) 1 := by
    have hm : MemLp (fun z : ℝ => z ^ 2) 2 (gaussianReal 0 1) :=
      Limits.memLp_two_of_growth (C := 1) (p := 2) (by fun_prop)
        (fun z => by
          rw [abs_of_nonneg (sq_nonneg z), sq_abs, one_mul]
          linarith) 1
    have h := CvP.pi_mean (gaussianReal 0 1) hm
    change CvP _ _ (Limits.gaussAvg (fun z => z ^ 2) 1) at h
    simpa only [Limits.gaussAvg_sq, NNReal.coe_one, stdPi] using h
  have hp := CvP.transport (μ' := baseLaw) (f := fun _ p => p.2)
    (fun _ => measurable_snd)
    (fun n => (measurePreserving_snd (μ := Limits.weightLaw 3 n) (ν := stdPi n)).map_eq) hv
  have hK (j j' : Fin 1) : CvP baseLaw (fun n p => (1 / (n : ℝ)) * ∑ i, p.2 i * p.2 i) 1 := by
    exact CvP.congr (fun n p => by simp only [pow_two, div_eq_mul_inv, mul_one, mul_comm]) hp
  have h := fresh_readout_clt_identity_holds (N := 3) (M := 1) baseLaw
    (fun _ p _ => p.2) (fun _ => measurable_pi_iff.mpr fun _ => measurable_snd)
    (fun _ _ => 1) (fun _ _ => 1) (by simp) hK Y (stdPi 3) hY
  let flatten (p : (Fin 3 → Fin 1 → ℝ) × Vec) : Joint := (fun e => p.1 e 0, p.2)
  have hf : Continuous flatten := by
    unfold flatten
    fun_prop
  have h' := (inLawTo_iff_tendstoInDistribution.1 h).continuous_comp hf
  have he : ((gaussField 3 (fun _ _ : Fin 1 => 1)).prod (stdPi 3)).map flatten =
      (stdPi 3).prod (stdPi 3) := by
    change (_ : Measure ((Fin 3 → Fin 1 → ℝ) × Vec)).map
      (Prod.map (fun G e => G e 0) id) = _
    rw [← Measure.map_prod_map _ _ (by fun_prop) measurable_id, Measure.map_id, gaussField_single_eval]
  apply inLawTo_iff_tendstoInDistribution.2
  refine CLT.tendstoInDistribution_of_map_eq (CLT.tendstoInDistribution_id_of_map_eq h' he)
    (fun n => Measurable.aemeasurable ?_) (fun n => ?_)
  · unfold lRead qRead initReadout moeH rows unitLinear wv wW2 wQ
    fun_prop
  · let extract (θ : MoeW 3 n) := ((wQ θ, wv θ), rows (wW2 θ))
    have hm : Measurable extract := by
      unfold extract wQ wv wW2 rows unitLinear
      fun_prop
    rw [← extract_law n, Measure.map_map (by
      unfold flatten Y unitLinear
      fun_prop) hm]
    congr 1
    funext θ
    refine Prod.ext rfl (funext fun e => ?_)
    simp [qRead, initReadout, moeH, flatten, Y, extract, unitLinear, scale]

private theorem continuous_frozenNext (η κ : ℝ) (hκ : 0 < κ) :
    Continuous (frozenNext η κ) := by
  have hs (e : Fin 3) : Continuous (fun p : Input => score p e) := by
    unfold score
    exact continuous_sigmoid.comp (by fun_prop)
  have hn : Continuous normalizer := continuous_finsetSum _ (fun e _ => hs e)
  have hp (p : Input) : 0 < normalizer p := by
    unfold normalizer
    exact Finset.sum_pos (fun e _ => Real.sigmoid_pos _) ⟨0, by simp [pair]⟩
  have hd : Continuous gradient := by
    have hc : Continuous ds := by
      unfold ds
      exact continuous_sigmoid.mul (continuous_const.sub continuous_sigmoid)
    have hq (e : Fin 3) : Continuous (fun p : Input => score p e / normalizer p) :=
      (hs e).div hn (fun p => (hp p).ne')
    have hA : Continuous (fun p : Input => ds (p.2 * p.1.2 0) / normalizer p) :=
      (hc.comp (by fun_prop)).div hn (fun p => (hp p).ne')
    unfold gradient
    fun_prop
  unfold frozenNext
  exact (by fun_prop : Continuous (fun p : Input => p.2 * p.1.2 0)).sub
    ((continuous_const.mul hd).div (hd.abs.add continuous_const)
      (fun p => ne_of_gt (add_pos_of_nonneg_of_pos (abs_nonneg _) hκ)))

private theorem chosenPair {n : ℕ} (hn : 0 < n) (xs : Fin 1 → Fin 2 → ℝ)
    (θ : MoeW 3 n) (h0 : qRead xs θ 2 < qRead xs θ 0) (h1 : qRead xs θ 2 < qRead xs θ 1) :
    moeSel (fun _ => 1) Real.sigmoid 2 (1 / (n : ℝ)) none θ (xs 0) = pair := by
  rw [moeSel_eq_initReadout Real.sigmoid_strictMono 2 (by positivity) xs θ hn 0]
  apply routeSel_eq_of_strict
  · simp [pair]
  · intro i hi j hj
    have hj2 : j = 2 := by fin_cases j <;> simp_all [pair]
    rw [hj2]
    have hi' : i = 0 ∨ i = 1 := by simpa [pair] using hi
    rcases hi' with rfl | rfl
    · exact h0
    · exact h1

private theorem gradient_at_zero (l q : Vec) :
    gradient ((l,q),0) = (l 0 - l 1) / 8 := by
  norm_num [gradient, normalizer, score, ds, pair, Finset.sum_insert, Real.sigmoid_zero]
  ring

private theorem stdPi_openPos (k : ℕ) : (stdPi k).IsOpenPosMeasure := by
  have : (gaussianReal 0 1).IsOpenPosMeasure :=
    (gaussianReal_absolutelyContinuous' 0 one_ne_zero).isOpenPosMeasure
  unfold stdPi
  infer_instance

private theorem nonconcentration (η κ β1 β2 : ℝ) (hη : 0 < η) (hκ : 0 < κ)
    (hβ1 : β1 < 1) (hβ2 : β2 < 1) (xs : Fin 1 → Fin 2 → ℝ) (c : ℝ) :
    ¬ CvP (moeLaw 3) (fun n θ => stepLogit η κ β1 β2 xs n θ 0) c := by
  intro hc
  let ν : Measure Joint := (stdPi 3).prod (stdPi 3)
  let embed (z : Joint) : Input := (z, 0)
  let X (n : ℕ) (θ : MoeW 3 n) : Input := ((lRead θ, qRead xs θ), scale n)
  have hs : Tendsto scale atTop (𝓝 0) := by
    unfold scale
    simp only [one_div]
    exact tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  have hd : CLT.CvPDist (moeLaw 3) (fun n _ => scale n) 0 :=
    CLT.cvp_iff_cvpDist.mp (CLT.cvp_of_tendsto hs)
  have hX : TendstoInDistribution X atTop embed (moeLaw 3) ν :=
    CLT.varying_continuous_comp_prodMk_cvpDist (g := id)
      (inLawTo_iff_tendstoInDistribution.mp (readouts_inLaw xs)) (fun _ => measurable_const) hd
      continuous_id
  -- Keep the same strict cutoff at both witnesses and vary only the member readout.
  let q : Vec := fun e => if e = 2 then 0 else 1
  let l : Vec := fun e => if e = 0 ∧ c = 0 then 1 else 0
  let F := frozenNext η κ
  have hF : Continuous F := continuous_frozenNext η κ hκ
  have hne : F (embed (l,q)) ≠ c := by
    change 0 * q 0 - η * gradient ((l,q),0) / (|gradient ((l,q),0)| + κ) ≠ c
    rw [gradient_at_zero]
    by_cases hz : c = 0
    · norm_num [l, hz, hη.ne']
      positivity
    · simpa [l, hz] using Ne.symm hz
  let ε := |F (embed (l,q)) - c| / 2
  have hε : 0 < ε := half_pos (abs_pos.mpr (sub_ne_zero.mpr hne))
  let G : Set Input := {p | p.1.2 2 < p.1.2 0 ∧ p.1.2 2 < p.1.2 1 ∧ ε < |F p - c|}
  have hq (e : Fin 3) : Continuous (fun p : Input => p.1.2 e) := by fun_prop
  have hG : IsOpen G :=
    (isOpen_lt (hq 2) (hq 0)).inter ((isOpen_lt (hq 2) (hq 1)).inter
      (isOpen_lt (continuous_const (y := ε)) (hF.sub (continuous_const (y := c))).abs))
  have hem : Measurable embed := by
    unfold embed
    fun_prop
  have hpos : 0 < (ν.map embed) G := by
    rw [Measure.map_apply hem hG.measurableSet]
    let := stdPi_openPos 3
    apply (hG.preimage (show Continuous embed by
      unfold embed
      fun_prop)).measure_pos ν
    refine ⟨(l,q), ?_⟩
    change q 2 < q 0 ∧ q 2 < q 1 ∧ ε < |F (embed (l,q)) - c|
    refine ⟨by norm_num [q], by norm_num [q], ?_⟩
    dsimp [ε] at hε ⊢
    linarith
  have hport := ProbabilityMeasure.le_liminf_measure_open_of_tendsto hX.tendsto hG
  change (ν.map embed) G ≤ liminf (fun n => ((moeLaw 3 n).map (X n)) G) atTop at hport
  have hle : ∀ᶠ n in atTop, ((moeLaw 3 n).map (X n)) G ≤
      moeLaw 3 n {θ | ε ≤ |stepLogit η κ β1 β2 xs n θ 0 - c|} := by
    filter_upwards [eventually_gt_atTop 0] with n hn
    rw [Measure.map_apply_of_aemeasurable (hX.forall_aemeasurable n) hG.measurableSet]
    apply measure_mono
    intro θ hθ
    change qRead xs θ 2 < qRead xs θ 0 ∧ qRead xs θ 2 < qRead xs θ 1 ∧
      ε < |F (X n θ) - c| at hθ
    change ε ≤ |stepLogit η κ β1 β2 xs n θ 0 - c|
    rw [exactStep hn η κ β1 β2 hβ1 hβ2 xs θ (chosenPair hn xs θ hθ.1 hθ.2.1)]
    exact hθ.2.2.le
  exact (not_le_of_gt hpos) ((hport.trans (liminf_le_liminf hle)).trans_eq (hc ε hε).liminf_eq)

end TopKLimit.OnsetEps

open TopKLimit.OnsetEps

/-- At onset damping, member zero's first Adam router logit has no deterministic probability limit. -/
theorem moe_router_onset_eps_random (η κ β1 β2 : ℝ) (hη : 0 < η) (hκ : 0 < κ)
    (hβ1 : 0 ≤ β1 ∧ β1 < 1) (hβ2 : 0 ≤ β2 ∧ β2 < 1) (xs : Fin 1 → Fin 2 → ℝ) :
    ∃ e : Fin 3, ∀ c : ℝ, ¬ Programs.CvP (moeLaw 3)
      (fun n θ => moeLogit (fun _ => 1) (1 / (n : ℝ))
        (moeAdamRun (fun _ => 1) (fun _ => 0) Real.sigmoid
          (fun z => Real.sigmoid z * (1 - Real.sigmoid z)) 2 (1 / (n : ℝ)) η β1 β2
          (κ / Real.sqrt n) (fun _ _ => 1) xs (fun _ => none) θ 1).1 (xs 0) e) c :=
  ⟨0, nonconcentration η κ β1 β2 hη hκ hβ1.2 hβ2.2 xs⟩

theorem moe_router_onset_eps_identity_holds : moe_router_onset_eps_identity :=
  moe_router_onset_eps_random

end TensorEngine
