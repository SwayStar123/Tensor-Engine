/- One instruction of a used-once NETSOR program: if the history averages obey a √n central limit theorem for
   every pseudo-Lipschitz test, so do the averages that include the fresh Gaussian coordinate, whose rows are
   √v̂ times iid standard noise given the history. -/
import TensorEngine.Proofs.CLT.CondLyapunov
import TensorEngine.Proofs.CLT.NetsorCLTFresh
import TensorEngine.Proofs.CLT.NetsorCLTRemainder

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Blocks (PLx)
open Limits Programs

local notation "sn" => Fin.snoc (α := fun _ => ℝ)

lemma inv_sqrt_mul (n : ℕ) (s : ℝ) : (Real.sqrt n)⁻¹ * s = Real.sqrt n * (s / n) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  have h2 : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt hn'.le
  field_simp
  rw [Real.sq_sqrt hn'.le]
  ring

/-- Gaussian mean of the test at the limit variance is the conditional average. -/
lemma condAvg_eq_scaleMean_sqrt {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hc : Continuous ψ) {q : ℝ}
    (hq : 0 ≤ q) (u : Fin k → ℝ) : condAvg ψ q.toNNReal u = scaleMean ψ u (Real.sqrt q) := by
  rw [condAvg_eq_scaleMean ψ hc, Real.coe_sqrt, Real.coe_toNNReal _ hq]

lemma condVar_eq_scaleVar {k : ℕ} {ψ : (Fin (k + 1) → ℝ) → ℝ} (hc : Continuous ψ) {q : ℝ}
    (hq : 0 ≤ q) (u : Fin k → ℝ) :
    condAvg (fun y => ψ y * ψ y) q.toNNReal u - condAvg ψ q.toNNReal u * condAvg ψ q.toNNReal u =
      scaleVar ψ u (Real.sqrt q) := by
  have hc2 : Continuous fun y => ψ y * ψ y := hc.mul hc
  rw [condAvg_eq_scaleMean_sqrt (ψ := fun y => ψ y * ψ y) hc2 hq, condAvg_eq_scaleMean_sqrt hc hq]
  simp only [scaleVar, scaleMean, sq]

variable {k : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

lemma isPL_scaleVar {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : PLx ψ) {q : ℝ} (hq : 0 ≤ q) :
    PLx (fun u => scaleVar ψ u (Real.sqrt q)) := by
  have h := PLx.sub (PLx.condAvg (PLx.mul hψ hψ) q.toNNReal)
    (PLx.mul (PLx.condAvg hψ q.toNNReal) (PLx.condAvg hψ q.toNNReal))
  have e : (fun u => scaleVar ψ u (Real.sqrt q)) = fun u =>
      condAvg (fun y => ψ y * ψ y) q.toNNReal u - condAvg ψ q.toNNReal u * condAvg ψ q.toNNReal u :=
    funext fun u => (condVar_eq_scaleVar hψ.continuous hq u).symm
  rw [e]
  exact h

/-- The average conditional variance of the fresh noise converges to its limit. -/
lemma fresh_variance_cvp (G : ∀ n, Ω n → Fin n → Fin k → ℝ) (T : ((Fin k → ℝ) → ℝ) → ℝ)
    (hLLN : ∀ f, PLx f → CvP μ (fun n ω => (∑ i, f (G n ω i)) / n) (T f))
    {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) {q : ℝ} (hq : 0 < q)
    (vh : ∀ n, Ω n → ℝ) (hvh : CvP μ vh q) :
    CvP μ (fun n ω => (∑ i, ∫ z, freshNoise ψ (G n ω i, vh n ω) z ^ 2 ∂gaussianReal 0 1) / n)
      (T (fun u => scaleVar ψ u (Real.sqrt q))) := by
  obtain ⟨K, hK0, hK⟩ := scaleVar_sub_le hψ (R := Real.sqrt q + 1) (by positivity)
  let w := fun u : Fin k → ℝ => (1 + ‖u‖) ^ (2 * p + 1)
  let a := fun j : ℕ => 1 / ((j : ℝ) + 1)
  have hd : Tendsto (fun j => K * a j * T w) atTop (𝓝 0) := by
    simpa only [a, mul_zero, zero_mul] using
      (tendsto_one_div_add_atTop_nhds_zero_nat.const_mul K).mul_const (T w)
  have hbase := hLLN _ (isPL_scaleVar (ψ := ψ) ⟨L, p, hψ⟩ hq.le)
  simp only [integral_freshNoise_sq hψ]
  refine Rate.lln_envelope Rate.rateClosed_probRate (μ := μ) (F := fun x u => scaleVar ψ u x)
    (θ₀ := Real.sqrt q) (D := fun j u => K * a j * w u) (Filter.Eventually.of_forall ?_) hd G (fun n ω => Real.sqrt (vh n ω))
    hbase ?_ ?_
  · intro j x u hx
    rw [Real.norm_eq_abs] at hx
    have h1 : a j ≤ 1 := (div_le_one (by positivity)).2 (by simp)
    have hq' := abs_of_nonneg (Real.sqrt_nonneg q)
    have hx' : |x| ≤ Real.sqrt q + 1 := by
      linarith only [abs_sub_abs_le_abs_sub x (Real.sqrt q), hx.trans h1, hq']
    refine (hK u x _ hx' (by linarith only [hq'])).trans ?_
    rw [mul_right_comm K (a j)]
    exact mul_le_mul_of_nonneg_left hx (by positivity)
  · intro j
    simp only [← Finset.mul_sum, mul_div_assoc]
    exact (CvP.const (μ := μ) (K * a j)).mul (hLLN _ (PLx.norm_pow (2 * p)))
  · intro δ hδ
    simp only [Real.norm_eq_abs]
    exact hvh.sqrt δ hδ

/-- The fourth moments of the fresh noise are negligible at scale n². -/
lemma fresh_four_cvp [∀ n, IsProbabilityMeasure (μ n)] (G : ∀ n, Ω n → Fin n → Fin k → ℝ)
    (T : ((Fin k → ℝ) → ℝ) → ℝ)
    (hLLN : ∀ f, PLx f → CvP μ (fun n ω => (∑ i, f (G n ω i)) / n) (T f))
    {ψ : (Fin (k + 1) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) {q : ℝ}
    (vh : ∀ n, Ω n → ℝ) (hvh : CvP μ vh q) :
    CvP μ (fun n ω => (∑ i, ∫ z, freshNoise ψ (G n ω i, vh n ω) z ^ 4 ∂gaussianReal 0 1) / (n : ℝ) ^ 2)
      0 := by
  set R := Real.sqrt (q + 1) with hR
  set Bc := ((|ψ 0| + |L|) * (1 + R) ^ (p + 1) * (1 + gMom (p + 1))) ^ 4 * gMom (4 * (p + 1)) with hBc
  have hw := hLLN _ (PLx.norm_pow (k := k) (4 * p + 3))
  have hU : CvP μ (fun n ω => Bc * ((∑ i, (1 + ‖G n ω i‖) ^ (4 * p + 3 + 1)) / n) * (1 / (n : ℝ))) 0 :=
    (((CvP.const (μ := μ) Bc).mul hw).mul
      (CvP.of_tendsto tendsto_one_div_atTop_nhds_zero_nat)).congr_lim (by simp)
  refine Rate.CvI.of_dom Rate.rateClosed_probRate (hvh 1 one_pos) (Rate.CvI.abs_sub hU) fun n ω hω' => ?_
  have hω : |vh n ω - q| < 1 := not_le.1 hω'
  rw [sub_zero]
  have hvl : vh n ω < q + 1 := by linarith [(abs_lt.1 hω).2]
  have hx : ∀ i, |Real.sqrt (G n ω i, vh n ω).2| ≤ R := fun i => by
    rw [abs_of_nonneg (Real.sqrt_nonneg _)]
    exact Real.sqrt_le_sqrt hvl.le
  have hnn : 0 ≤ (∑ i, ∫ z, freshNoise ψ (G n ω i, vh n ω) z ^ 4 ∂gaussianReal 0 1) / (n : ℝ) ^ 2 :=
    div_nonneg (Finset.sum_nonneg fun i _ => integral_nonneg fun z => by positivity) (by positivity)
  rw [abs_of_nonneg hnn]
  refine le_trans ?_ (le_abs_self _)
  have hsum : ∑ i, ∫ z, freshNoise ψ (G n ω i, vh n ω) z ^ 4 ∂gaussianReal 0 1 ≤
      Bc * ∑ i, (1 + ‖G n ω i‖) ^ (4 * p + 3 + 1) := by
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    refine (integral_freshNoise_four_le hψ (hx i)).trans (le_of_eq ?_)
    have : ((1 + ‖G n ω i‖) ^ (p + 1)) ^ 4 = (1 + ‖G n ω i‖) ^ (4 * p + 3 + 1) := by
      rw [← pow_mul]
      congr 1
      ring
    simp only [hBc, this]
    ring
  calc _ ≤ (Bc * ∑ i, (1 + ‖G n ω i‖) ^ (4 * p + 3 + 1)) / (n : ℝ) ^ 2 :=
        div_le_div_of_nonneg_right hsum (by positivity)
    _ = _ := by ring

variable [∀ n, IsProbabilityMeasure (μ n)] in
/-- **One instruction.** The statistic of the averages including the fresh coordinate g = √v̂ z is the
    fresh noise (conditionally Lyapunov), plus the history fluctuation of the lifted test, plus a remainder
    vanishing in probability; the fresh noise is asymptotically independent of the history. -/
theorem netsor_step_clt (G : ∀ n, Ω n → Fin n → Fin k → ℝ) (hG : ∀ n, Measurable (G n))
    (T C : ((Fin k → ℝ) → ℝ) → ℝ)
    (hT : ∀ f g (c : ℝ), PLx f → PLx g → T (fun u => f u + c * g u) = T f + c * T g)
    (hLLN : ∀ f, PLx f → CvP μ (fun n ω => (∑ i, f (G n ω i)) / n) (T f))
    (hCLT : ∀ f, PLx f → TendstoInDistribution
      (fun (n : ℕ) ω => Real.sqrt n * ((∑ i, f (G n ω i)) / n - T f)) atTop id μ
      (gaussianReal 0 (C f).toNNReal))
    (hC : ∀ f, PLx f → 0 ≤ C f)
    (σ : ℝ) {φ : (Fin k → ℝ) → ℝ} (hφ : PLx φ) (hq : 0 < σ ^ 2 * T (fun u => φ u ^ 2))
    {ψ : (Fin (k + 1) → ℝ) → ℝ} (hψ : PLx ψ) :
    TendstoInDistribution
      (fun (n : ℕ) (p : Ω n × (Fin n → ℝ)) => Real.sqrt n *
        ((∑ i, ψ (sn (G n p.1 i) (Real.sqrt (σ ^ 2 * ((∑ j, φ (G n p.1 j) ^ 2) / n)) * p.2 i))) / n -
          T (condAvg ψ (σ ^ 2 * T (fun u => φ u ^ 2)).toNNReal)))
      atTop id (fun n => (μ n).prod (Measure.pi fun _ : Fin n => gaussianReal 0 1))
      (gaussianReal 0 (T (fun u => condAvg (fun y => ψ y * ψ y) (σ ^ 2 * T (fun u => φ u ^ 2)).toNNReal u -
          condAvg ψ (σ ^ 2 * T (fun u => φ u ^ 2)).toNNReal u *
            condAvg ψ (σ ^ 2 * T (fun u => φ u ^ 2)).toNNReal u) +
        C (fun u => condAvg ψ (σ ^ 2 * T (fun u => φ u ^ 2)).toNNReal u +
          T (slopeTest ψ (σ ^ 2 * T (fun u => φ u ^ 2))) * (σ ^ 2 * φ u ^ 2))).toNNReal) := by
  obtain ⟨L, p, hψ'⟩ := hψ
  have hψc : Continuous ψ := hψ'.continuous
  have hφ2 : PLx (fun u => φ u ^ 2) := hφ.sq
  generalize hqd : σ ^ 2 * T (fun u => φ u ^ 2) = q at hq ⊢
  -- the variance estimate and its fluctuation
  set vh : ∀ n, Ω n → ℝ := fun n ω => σ ^ 2 * ((∑ j, φ (G n ω j) ^ 2) / n) with hvhdef
  have hvhm : ∀ n, Measurable (vh n) := fun n =>
    (measurable_avg (hG n) hφ2.continuous).const_mul (σ ^ 2)
  have hvh : CvP μ vh q := by
    have := (CvP.const (μ := μ) (σ ^ 2)).mul (hLLN _ hφ2)
    rwa [hqd] at this
  have hA : TendstoInDistribution (fun (n : ℕ) ω => Real.sqrt n * (vh n ω - q)) atTop
      (fun x : ℝ => σ ^ 2 * x) μ (gaussianReal 0 (C (fun u => φ u ^ 2)).toNNReal) := by
    have h := (hCLT _ hφ2).continuous_comp (g := fun x : ℝ => σ ^ 2 * x) (by fun_prop)
    have e : (fun (n : ℕ) ω => Real.sqrt n * (vh n ω - q)) = fun (n : ℕ) =>
        (fun x : ℝ => σ ^ 2 * x) ∘ (fun ω => Real.sqrt n *
          ((∑ i, φ (G n ω i) ^ 2) / n - T (fun u => φ u ^ 2))) := by
      funext n ω
      simp only [hvhdef, Function.comp]
      rw [← hqd]
      ring
    rw [e]
    exact h
  -- the lifted test
  set m : (Fin k → ℝ) → ℝ := condAvg ψ q.toNNReal with hmdef
  set d : ℝ := T (slopeTest ψ q) with hd
  have hm : PLx m := PLx.condAvg ⟨L, p, hψ'⟩ _
  have hmq : ∀ u, m u = scaleMean ψ u (Real.sqrt q) := fun u =>
    condAvg_eq_scaleMean_sqrt hψc hq.le u
  set Lψ : (Fin k → ℝ) → ℝ := fun u => m u + d * (σ ^ 2 * φ u ^ 2) with hLψdef
  have hLψ : PLx Lψ := hm.add ((hφ2.const_mul (σ ^ 2)).const_mul d)
  have hTL : T Lψ = T m + d * q := by
    have e : Lψ = fun u => m u + (d * σ ^ 2) * φ u ^ 2 := funext fun u => by
      simp only [hLψdef]
      ring
    rw [e, hT m _ (d * σ ^ 2) hm hφ2, mul_assoc, hqd]
  have hY := hCLT Lψ hLψ
  have hR := variance_replacement_cvp G hG T hLLN hψ' hq vh hvhm hvh hA
  -- the fresh noise
  have hGm : ∀ n, Measurable (fun ω i => (G n ω i, vh n ω)) := fun n =>
    measurable_pi_iff.2 fun i => ((measurable_pi_apply i).comp (hG n)).prodMk (hvhm n)
  have hYm : ∀ n : ℕ, Measurable (fun ω => Real.sqrt n * ((∑ i, Lψ (G n ω i)) / n - T Lψ)) := fun n =>
    ((measurable_avg (hG n) hLψ.continuous).sub_const _).const_mul _
  have h4 : ∀ x : (Fin k → ℝ) × ℝ, MemLp (freshNoise ψ x) 4 (gaussianReal 0 1) := by
    intro x
    have hc : Continuous (freshNoise ψ x) := by
      unfold freshNoise
      exact (hψc.comp (continuous_const.finSnoc (continuous_const.mul continuous_id))).sub
        continuous_const
    exact memLp_four_of_growth hc (B := ((|ψ 0| + |L|) * (1 + |Real.sqrt x.2|) ^ (p + 1) *
      (1 + gMom (p + 1))) * (1 + ‖x.1‖) ^ (p + 1)) (q := p + 1)
      fun z => abs_freshNoise_le hψ' le_rfl z
  have hs : 0 ≤ T (fun u => scaleVar ψ u (Real.sqrt q)) := by
    refine CvP.nonneg (hLLN _ (isPL_scaleVar ⟨L, p, hψ'⟩ hq.le)) (fun n ω => ?_)
    refine div_nonneg (Finset.sum_nonneg fun i _ => ?_) (Nat.cast_nonneg n)
    have := integral_freshNoise_sq hψ' (G n ω i, q)
    dsimp only at this
    rw [← this]
    exact integral_nonneg fun z => sq_nonneg _
  have hfresh := conditional_lyapunov_clt μ (gaussianReal 0 (C Lψ).toNNReal) hYm hY
    (gaussianReal 0 1) (freshNoise ψ) (measurable_freshNoise hψc) (fun n ω i => (G n ω i, vh n ω)) hGm
    (integral_freshNoise hψ') h4 hs (fresh_variance_cvp G T hLLN hψ' hq vh hvh)
    (fresh_four_cvp G T hLLN hψ' vh hvh)
  have hsum := hfresh.continuous_comp (g := fun x : ℝ × ℝ => x.1 + x.2) (by fun_prop)
  have hlaw : ((gaussianReal 0 (C Lψ).toNNReal).prod
      (gaussianReal 0 (T (fun u => scaleVar ψ u (Real.sqrt q))).toNNReal)).map
        (fun x : ℝ × ℝ => x.1 + x.2) =
      gaussianReal 0 (T (fun u => scaleVar ψ u (Real.sqrt q)) + C Lψ).toNNReal := by
    have := gaussianReal_conv_gaussianReal (m₁ := 0) (m₂ := 0) (v₁ := (C Lψ).toNNReal)
      (v₂ := (T (fun u => scaleVar ψ u (Real.sqrt q))).toNNReal)
    rw [add_zero, ← Real.toNNReal_add (hC Lψ hLψ) hs, add_comm] at this
    exact this
  have hsum' := tendstoInDistribution_id_of_map_eq hsum hlaw
  -- the remainder, lifted to the product space
  have hRm : ∀ n : ℕ, Measurable (fun p : Ω n × (Fin n → ℝ) =>
      Real.sqrt n * ((∑ i, scaleMean ψ (G n p.1 i) (Real.sqrt (vh n p.1))) / n -
        (∑ i, scaleMean ψ (G n p.1 i) (Real.sqrt q)) / n) -
      d * (Real.sqrt n * (vh n p.1 - q))) := by
    intro n
    have h1 : ∀ i, Measurable fun ω => scaleMean ψ (G n ω i) (Real.sqrt (vh n ω)) := fun i =>
      (measurable_scaleMean hψc).comp (((measurable_pi_apply i).comp (hG n)).prodMk (hvhm n))
    have h2 : ∀ i, Measurable fun ω => scaleMean ψ (G n ω i) (Real.sqrt q) := fun i => by
      have : ∀ ω, scaleMean ψ (G n ω i) (Real.sqrt q) = m (G n ω i) := fun ω => (hmq _).symm
      simp_rw [this]
      exact (hm.continuous.measurable).comp ((measurable_pi_apply i).comp (hG n))
    have h3 : Measurable fun ω => Real.sqrt n * ((∑ i, scaleMean ψ (G n ω i) (Real.sqrt (vh n ω))) / n -
        (∑ i, scaleMean ψ (G n ω i) (Real.sqrt q)) / n) -
        d * (Real.sqrt n * (vh n ω - q)) :=
      (((Finset.measurable_sum _ fun i _ => h1 i).div_const _).sub
        ((Finset.measurable_sum _ fun i _ => h2 i).div_const _)).const_mul _ |>.sub
        ((((hvhm n).sub_const q).const_mul _).const_mul _)
    exact h3.comp measurable_fst
  have hRcvp := CvP.prod_fst (ν := fun n => Measure.pi fun _ : Fin n => gaussianReal 0 1) hR
  have hfin := varying_continuous_comp_prodMk_const
    (μ := fun n => (μ n).prod (Measure.pi fun _ : Fin n => gaussianReal 0 1)) hsum' hRm hRcvp
    (g := fun x : ℝ × ℝ => x.1 + x.2) (by fun_prop)
  have hid : ∀ (n : ℕ) (p : Ω n × (Fin n → ℝ)),
      Real.sqrt n * ((∑ i, ψ (sn (G n p.1 i) (Real.sqrt (vh n p.1) * p.2 i))) / n - T m) =
        (Real.sqrt n * ((∑ i, Lψ (G n p.1 i)) / n - T Lψ) +
          (Real.sqrt n)⁻¹ * ∑ i, freshNoise ψ (G n p.1 i, vh n p.1) (p.2 i)) +
        (Real.sqrt n * ((∑ i, scaleMean ψ (G n p.1 i) (Real.sqrt (vh n p.1))) / n -
          (∑ i, scaleMean ψ (G n p.1 i) (Real.sqrt q)) / n) - d * (Real.sqrt n * (vh n p.1 - q))) := by
    intro n p
    have hF : (Real.sqrt n)⁻¹ * ∑ i, freshNoise ψ (G n p.1 i, vh n p.1) (p.2 i) =
        Real.sqrt n * ((∑ i, ψ (sn (G n p.1 i) (Real.sqrt (vh n p.1) * p.2 i))) / n -
          (∑ i, scaleMean ψ (G n p.1 i) (Real.sqrt (vh n p.1))) / n) := by
      rw [inv_sqrt_mul]
      simp only [freshNoise, Finset.sum_sub_distrib]
      ring
    have hY' : Real.sqrt n * ((∑ i, Lψ (G n p.1 i)) / n - T Lψ) =
        Real.sqrt n * ((∑ i, scaleMean ψ (G n p.1 i) (Real.sqrt q)) / n - T m) +
          d * (Real.sqrt n * (vh n p.1 - q)) := by
      have h1 : ∑ i, Lψ (G n p.1 i) = ∑ i, scaleMean ψ (G n p.1 i) (Real.sqrt q) +
          d * σ ^ 2 * ∑ i, φ (G n p.1 i) ^ 2 := by
        simp only [hLψdef, hmq, Finset.sum_add_distrib, ← Finset.mul_sum]
        ring
      rw [h1, hTL]
      simp only [hvhdef]
      ring
    rw [hF, hY']
    ring
  have hsfun : (fun u => condAvg (fun y => ψ y * ψ y) q.toNNReal u - m u * m u) =
      fun u => scaleVar ψ u (Real.sqrt q) := funext fun u => condVar_eq_scaleVar hψc hq.le u
  rw [hsfun]
  refine hfin.congr (T := id) (fun n => Eventually.of_forall fun p => (hid n p).symm)
    (Eventually.of_forall fun ξ => ?_)
  simp

#print axioms netsor_step_clt

end TensorEngine.CLT
