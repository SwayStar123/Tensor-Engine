import TensorEngine.Proofs.TP4bLimits.Clip.Tangent

open MeasureTheory ProbabilityTheory Filter
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

open Programs.OuterAS

private def silentSGD : Routine 0 1 :=
  ⟨1, fun _ t g => g (Fin.last t), fun _ _ => 0⟩

private def silentLogit {n : ℕ} (t : ℕ) (z : Draw 0 1 n) : ℝ :=
  finiteNT .unscaled id (fun _ _ => 1) (1/2) silentSGD t z 0

/-- The zero signal leaves only shrinkage in the two executed weight tensors. -/
private theorem silent_logit_increment {n : ℕ} (z : Draw 0 1 n) :
    silentLogit 1 z - silentLogit 0 z = -(3/4) * silentLogit 0 z := by
  let p := AbcdParam.ntp 1
  let ξ : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
  let ν : Divisor 0 1 := Rule.finite .unscaled p
  have hinit : initial (Rule.param .unscaled p) z = initial p z := rfl
  have hzero (past : Fin 1 → Weights 0 1 n) (e : Edge 0 1 n) :
      rawUpdate (Rule.param .unscaled p) id ξ silentSGD 0 past e = 0 := by
    simp [rawUpdate, silentSGD, optimizerInput]
  have htrained : trained (Rule.param .unscaled p) id ξ silentSGD (1 - 1/2) ν 1 z =
      fun e => (1/2 : ℝ) * initial p z e := by
    funext e
    simp only [trained, history, Fin.snoc_last, hzero, mul_zero, zero_div, sub_zero, hinit]
    ring
  change logits id ξ (trained (Rule.param .unscaled p) id ξ silentSGD (1 - 1/2) ν 1 z) 0 -
    logits id ξ (initial p z) 0 = -(3/4) * logits id ξ (initial p z) 0
  rw [htrained]
  simp only [logits, preact, Ops.linear_apply, id_eq, ξ, Fin.sum_univ_one, mul_one]
  have hsum :
      (∑ j : Fin n, (1/2 : ℝ) * initial p z (.output j) * ((1/2 : ℝ) * initial p z (.input j 0))) =
        (1/4 : ℝ) * ∑ j : Fin n, initial p z (.output j) * initial p z (.input j 0) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  rw [hsum]
  ring

/- [thm:NTlimitWD, TP4b:2387–2392]
\mathring{\ff}_{t+1} - \mathring{\ff}_{0}&=
  -\eta
  \sum_{s=0}^t (1 - \lambda)^{t-s} \Diag\sum_{l=1}^{L+1}
  \la{d\hh^{l}_{t+1}}
  \Qketdbra{d\hh^{l}_{s}}{\cchi_s}{\xx^{l-1}_{s}}
  {\xx^{l-1}_{t+1}}\ra.
Here L=d=B=1, input 1, φ=id, Q=SGD, ε=0, η=1, λ=1/2, with the prescribed
independent Gaussian NTP weights. The derivative, optimizer and signal are PL.
Every barred update vanishes. The printed right side predicts a zero increment. -/
/-- Decaying both weights of the linear one-hidden-layer MLP multiplies its logit by one quarter. -/
theorem silent_decay_step {n : ℕ} (hn : 0 < n) (z : Draw 0 1 n) :
    silentLogit 1 z - silentLogit 0 z = -(3/4) * silentLogit 0 z := by
  exact silent_logit_increment z

/-- The discrepancy in [thm:NTlimitWD] has limiting variance 9/16 even with no optimizer update. -/
theorem silent_decay_increment :
    TendstoInDistribution (fun n (z : Draw 0 1 n) => silentLogit 1 z - silentLogit 0 z)
      atTop id (primitiveLaw 0 2) (gaussianReal 0 (9/16)) := by
  let ξ : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
  let i : NT.Site 0 1 := (0, 0)
  have hi (a : NT.Site 0 1) : a = i := Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))
  let K : Matrix (NT.Site 0 1) (NT.Site 0 1) ℝ :=
    NT.decayCov (T := 0) (B := 1) 1 (fun a b => ∑ j : Fin 1, ξ a.2 j * ξ b.2 j)
  have hK : K = 1 := by
    ext a b
    rw [hi a, hi b]
    simp [K, NT.decayCov, ξ, Matrix.one_apply_eq]
  have hp : MeasurePreserving (fun g : EuclideanSpace ℝ (NT.Site 0 1) => g i)
      (multivariateGaussian 0 (1 : Matrix (NT.Site 0 1) (NT.Site 0 1) ℝ)) (gaussianReal 0 1) := by
    simpa [Matrix.one_apply_eq] using
      (measurePreserving_eval_multivariateGaussian (μ := (0 : EuclideanSpace ℝ (NT.Site 0 1)))
        Matrix.PosSemidef.one (i := i))
  have hcov : NT.baseCov 0 0 (B := 1) id ξ 1 = 1 := by
    ext a b
    rw [hi a, hi b]
    change (1 : ℝ) ^ (i.1.val + i.1.val) *
        (∫ x : NT.SiteValues 0 1, x i * x i ∂(((multivariateGaussian 0 K).map WithLp.ofLp).map id)) =
      (1 : Matrix (NT.Site 0 1) (NT.Site 0 1) ℝ) i i
    rw [one_pow, one_mul, Measure.map_id, hK, Matrix.one_apply_eq,
      integral_map (by fun_prop) (by fun_prop)]
    have hm := integral_map (μ := multivariateGaussian 0 (1 : Matrix (NT.Site 0 1) (NT.Site 0 1) ℝ)) hp.measurable.aemeasurable (f := fun x : ℝ => x * x) (by fun_prop)
    rw [hp.map_eq] at hm
    rw [← hm]
    simpa only [← sq, NNReal.coe_one] using integral_sq_gaussianReal_zero 1
  have hs : Smooth id silentSGD := by
    refine ⟨differentiable_id, ?_, ?_, ?_⟩
    · simpa only [deriv_id] using (Blocks.PLx.const (n := 1) 1)
    · intro t a
      exact Blocks.PLx.const 0
    · intro l t
      exact Blocks.PLx.coord (Fin.last t)
  have hgp := NT.baseline_gp 0 0 id ξ silentSGD hs 1
  rw [hcov] at hgp
  let f : NT.SiteValues 0 1 → ℝ := fun v => -(3/4 : ℝ) * v i
  have h := hgp.continuous_comp (g := f) (by
    dsimp [f]
    fun_prop)
  have hinc : TendstoInDistribution (fun n (z : Draw 0 1 n) => silentLogit 1 z - silentLogit 0 z)
      atTop (f ∘ WithLp.ofLp) (primitiveLaw 0 2)
      (multivariateGaussian 0 (1 : Matrix (NT.Site 0 1) (NT.Site 0 1) ℝ)) := by
    refine h.congr (fun n => ae_of_all _ fun z => ?_) (ae_of_all _ fun _ => rfl)
    change -(3/4 : ℝ) * logits id ξ
      (fun e => (1 : ℝ) ^ i.1.val * initial (AbcdParam.ntp 1) z e) i.2 = _
    simp only [one_pow, one_mul]
    exact (silent_logit_increment z).symm
  have hmap : (multivariateGaussian 0 (1 : Matrix (NT.Site 0 1) (NT.Site 0 1) ℝ)).map
      (f ∘ WithLp.ofLp) = gaussianReal 0 (9/16) := by
    change (multivariateGaussian 0 (1 : Matrix (NT.Site 0 1) (NT.Site 0 1) ℝ)).map
      ((fun x : ℝ => -(3/4 : ℝ) * x) ∘ fun g : EuclideanSpace ℝ (NT.Site 0 1) => g i) = _
    have hv : (⟨(-(3/4 : ℝ)) ^ 2, sq_nonneg _⟩ : NNReal) = 9/16 := by
      apply Subtype.ext
      change (-(3/4 : ℝ)) ^ 2 = ((9/16 : NNReal) : ℝ)
      norm_num [Nonneg.coe_div]
    rw [← Measure.map_map (by fun_prop) hp.measurable, hp.map_eq, gaussianReal_map_const_mul,
      mul_zero, mul_one]
    congr 1
  refine ⟨hinc.forall_aemeasurable, aemeasurable_id, ?_⟩
  simpa only [hmap, Measure.map_id] using hinc.tendsto

end TensorEngine.TP4bLimits.Clip
