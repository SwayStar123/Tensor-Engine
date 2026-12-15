import TensorEngine.Proofs.DyckTower.Regression

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX (restrRow measurable_restrRow)

namespace Witness

variable {C : Type} {M k r : ℕ} {U : Usage C M 0} (W : Witness U k r)
variable [Fintype C] [DecidableEq C] [Nonempty C] (n : PosProfile C) {i j : ℕ}

private lemma second (a : ℝ) {v : ℝ} (hv : 0 ≤ v) :
    (∫ x, (a + √v*x)^2 ∂gaussianReal 0 1) = a^2 + v := by
  rw [← integral_map (f := fun x : ℝ => x^2) (by fun_prop) (by fun_prop), map_affine_gaussianReal,
    sq_sqrt hv]
  have hi : MemLp id 2 (gaussianReal a v.toNNReal) := memLp_id_gaussianReal 2
  have he := variance_eq_sub hi
  rw [variance_id_gaussianReal, coe_toNNReal _ hv] at he
  simp only [Pi.pow_apply,id, integral_id_gaussianReal] at he
  linarith

lemma gaussFirst (a s : ℝ) : (∫ x, a + s*x ∂gaussianReal 0 1) = a := by
  rw [← integral_map (f := fun x : ℝ => x) (by fun_prop) (by fun_prop), map_affine_gaussianReal,
    integral_id_gaussianReal]

private lemma evaluate (hj : j < W.stop) (f : Row (j+1) → ℝ)
    (hm : Measurable f) (hp : PolyBounded f) :
    (∫ u, f (restrRow hj u) ∂W.μ n) =
      ∫ u, ∫ z, f (Fin.snoc u (W.mean n j u + √(W.Q n j)*z)) ∂gaussianReal 0 1 ∂W.lawAt n j := by
  have : IsProbabilityMeasure (W.lawAt n j) := W.probability n hj.le
  let S := stepRow W.program.mat W.program.tr (W.scales n).σ (W.φ n) (W.scales n).γ (W.lawAt n j)
  have hs : Measurable S := measurable_population_step W.borel hj
  have hi : Integrable f (W.lawAt n (j+1)) :=
    (polynomial_population W.borel (fun a _ => W.growth n a) hj).integrable hm.aestronglyMeasurable hp
  have hl : W.lawAt n (j+1) = ((W.lawAt n j).prod (gaussianReal 0 1)).map S := population_step_law
  rw [hl,integrable_map_measure hm.aestronglyMeasurable hs.aemeasurable] at hi
  rw [W.prior n hj f hm, hl,integral_map hs.aemeasurable hm.aestronglyMeasurable,
    integral_prod (fun p => f (S p)) hi]
  rfl

lemma secondMoment (hj : j < W.stop) {t : ℕ} (ht : t ≤ j) {d : ℝ}
    (h : ∀ u, W.mean n j u = d * W.X n j t u) :
    (∫ u, eg u j ^ 2 ∂W.μ n) = d^2 * W.Q n t + W.Q n j := by
  have e := W.evaluate n hj (fun u => eg u j * eg u j)
    ((measurable_eg ..).mul (measurable_eg ..)) ((polyBounded_eg _).mul (polyBounded_eg _))
  have hk (u : Row (j+1)) : eg u j = u (Fin.last j) := by simp [eg,Fin.last]
  have he (u : Row W.stop) : eg (restrRow hj u) j = eg u j := by simp [eg,hj,restrRow]
  have hq : 0 ≤ W.Q n j := integral_nonneg fun _ => sq_nonneg _
  simp only [he, hk, Fin.snoc_last, ← sq, second _ hq,h,mul_pow] at e
  rw [e]
  have : IsProbabilityMeasure (W.lawAt n j) := W.probability n hj.le
  have hi := (population_inp_memLp (p := W.scales n) W.borel (fun a _ => W.growth n a) hj t).integrable_sq
  rw [integral_add (hi.const_mul _) (integrable_const _), integral_const_mul, integral_const, probReal_univ,
    one_smul,W.stageEnergy n (ht.trans_lt hj) ht hj.le]
  simp only [popGram,sq,lawAt,φ]

lemma crossMoment (hj : j < W.stop) {t : ℕ} (ht : t ≤ j) (hi : i < j) {d : ℝ}
    (h : ∀ u, W.mean n j u = d * W.X n j t u) :
    (∫ u, eg u i * eg u j ∂W.μ n) = d * W.angle n i t := by
  have e := W.evaluate n hj (fun u => eg u i * eg u j)
    ((measurable_eg ..).mul (measurable_eg ..)) ((polyBounded_eg _).mul (polyBounded_eg _))
  have hk (u : Row (j+1)) : eg u j = u (Fin.last j) := by simp [eg,Fin.last]
  have he {a : ℕ} (ha : a ≤ j) (u : Row W.stop) : eg (restrRow hj u) a = eg u a := by
    simp [eg,ha.trans_lt hj,Nat.lt_succ_iff.mpr ha,restrRow]
  have hi' (u : Row j) (y : ℝ) : eg (Fin.snoc u y) i = eg u i := by
    change eg (Fin.snoc (α := fun _ => ℝ) u y) i = _
    simp only [eg, dite_eq_left hi, dite_eq_left (Nat.lt_succ_of_lt hi)]
    exact Fin.snoc_castSucc (α := fun _ => ℝ) y u ⟨i,hi⟩
  simp only [he hi.le, he le_rfl, hk, hi', Fin.snoc_last, integral_const_mul, gaussFirst,h] at e
  rw [e, W.stageAngle n hi ht hj.le, ← integral_const_mul]
  exact integral_congr_ae (ae_of_all _ fun _ => mul_left_comm ..)

lemma marginal (hj : j < W.stop) {d : ℝ} (h : ∀ u, W.mean n j u = d)
    {f : ℝ → ℝ} (hf : Measurable f) :
    (∫ u, f (eg u j) ∂W.μ n) = ∫ z, f (d + √(W.Q n j) * z) ∂gaussianReal 0 1 := by
  have : IsProbabilityMeasure (W.lawAt n j) := W.probability n hj.le
  have hs := measurable_population_step (p := W.scales n) W.borel hj
  have hm : Measurable (fun u : Row (j+1) => f (u (Fin.last j))) := hf.comp (measurable_pi_apply _)
  have he := W.prior n hj _ hm
  rw [lawAt, population_step_law,integral_map hs.aemeasurable hm.aestronglyMeasurable] at he
  change _ = ∫ x, f ((Fin.snoc (α := fun _ => ℝ) x.1
    (W.mean n j x.1 + √(W.Q n j)*x.2)) (Fin.last j)) ∂(W.lawAt n j).prod (gaussianReal 0 1) at he
  simp only [Fin.snoc_last, h] at he
  refine Eq.trans (b := ∫ u, f (restrRow hj u (Fin.last j)) ∂W.μ n) ?_ (he.trans ?_)
  · simp [eg,hj,restrRow,Fin.last]
  simpa only [probReal_univ,one_smul] using (integral_fun_snd (μ := W.lawAt n j)
    (ν := gaussianReal 0 1) (fun z => f (d + √(W.Q n j)*z)))

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
