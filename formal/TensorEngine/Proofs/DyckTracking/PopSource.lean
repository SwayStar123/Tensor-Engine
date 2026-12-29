/- Translate the actual Gaussian innovations. The component in the kernel of the
   reconstruction has no effect, even when the gates are discontinuous. -/
import TensorEngine.Proofs.DyckTracking.PopFrame

open MeasureTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward PathJet

variable {C ι : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k L : ℕ}
  {U : Usage C M 0} {cost : ι → ℕ → ℕ → ℝ} {a : ι → Entries k}
  {B : Table L} {P : ι → Knobs L} {E : ℝ} {m : PosProfile C}

omit [Fintype C] [Nonempty C] in
private lemma forward_shift {R : Row k →L[ℝ] Row k} (ht : Adapted U cost a R B P E)
    (i : ι) (x v : Row k) (t : ℝ) (hr : Reads U (xg U k)) (hs : StrictPast (pulls U R (a i)))
    (hp : ∀ z, R (R z) = R z) :
    R (forward (drift U B (R v) R (xg U k) (P i + t • source)) x k) =
      R (forward (pulls U R (a i)) (x + t • v) k) := by
  let f := pulls U R (a i)
  let g := drift U B (R v) R (xg U k) (P i + t • source)
  let y := forward f (x + t • v) k
  let z := y + t • R v - t • v
  have he : R z = R y := by
    unfold z
    rw [map_sub, map_add, map_smul, map_smul, hp, add_sub_cancel_right]
  have hg : g z = t • R v + f y := by
    simp only [g, drift, shift, source, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd,
      ht.base, zero_add, smul_eq_mul, mul_one, smul_zero, add_zero, he, ht.sum, f]
  have hx : z - g z = x := by
    have hy : y = x + t • v + f y := hs.fixed _
    rw [hg]
    unfold z
    conv_lhs =>
      lhs
      lhs
      lhs
      rw [hy]
    abel
  have hfix : forward g x k = z :=
    (congrArg (fun w => forward g w k) hx.symm).trans
      ((strict_drift (ht.comp _ (hp v)) hr _).forward_sub z)
  exact (congrArg R hfix).trans he

variable (h : FreeReusable U K) (hk : k < K)
include h hk

private lemma translate (ht : Adapted U cost a (project U m k) B P E)
    (W : Row k ≃L[ℝ] Row k) (i : ι) (v : Row k) (t : ℝ) :
    mean U B (project U m k (W v)) (project U m k) (xg U k) (density W) (P i + t • source) =
      ∫ x, predicted U (project U m k) W (a i) (x + t • v) ∂stdPi k := by
  let R := project U m k
  have hr := reads_xg (prefix_free h hk)
  rw [mean_eq (ht.comp _ (project_proj h hk.le _)) hr (regular_xg (prefix_free h hk) R).meas (density_meas W)]
  let F (x) := xg U k k (R (forward (pulls U R (a i)) (x + t • W v) k))
  have hm : Measurable F := (predicted_meas h hk R (ContinuousLinearEquiv.refl ℝ _) (a i)).comp
    (measurable_id.add_const _)
  refine Eq.trans ?_ ((integral_density W hm).trans ?_)
  · refine integral_congr_ae (ae_of_all _ fun x => ?_)
    beta_reduce
    rw [forward_shift ht i x (W v) t hr (pulls_strict h hk m _) (project_proj h hk.le)]
  · refine integral_congr_ae (ae_of_all _ fun x => ?_)
    beta_reduce
    rw [predicted, map_add, map_smul]

/-- Identify the source derivative with the innovation moment of the population input. -/
lemma Adapted.source_moment (ht : Adapted U cost a (project U m k) B P E)
    (W : Row k ≃L[ℝ] Row k) (i : ι) (v : Row k)
    (hg : PolyBounded (predicted U (project U m k) W (a i))) :
    response [] (mean U B (project U m k (W v)) (project U m k) (xg U k) (density W)) (P i) =
      ∫ x, predicted U (project U m k) W (a i) x * (v ⬝ᵥ x) ∂stdPi k := by
  obtain ⟨_, hb⟩ := ShiftBox.exp_bound hg
  have hd := AdamSde.hasDerivAt_shift v (predicted_meas h hk _ _ _) hb 0
  simp only [zero_mul, add_zero] at hd
  change deriv (fun t : ℝ => mean U B (project U m k (W v)) (project U m k) (xg U k) (density W)
    (P i + t • source)) 0 = _
  rw [funext (translate h hk ht W i v)]
  exact hd.deriv

end TensorEngine.DyckTracking.AllRoots
