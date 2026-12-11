-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.OffRankEvents
import TensorEngine.Proofs.ParamControlled.Clamp
import TensorEngine.Proofs.ParamControlled.CovariateRow
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (e : ExtSpec M l)

/-- The regularity interface for the starred row with a jointly varying external parameter. -/
structure ExtStageLocReg (r : ℝ) (k : ℕ) : Prop where
  state : ∀ (s : Fin k) (q : Fin 2),
    LocReg (fun (v : ParG k × (Fin l → ℝ)) ξ =>
      stG e.mat e.tr e.σ (e.atParam (clampBox e.center r v.2)).φ k v.1 ξ s q)
      (e.limit.star k, e.center)
  input : ∀ a ≤ k, a < e.K →
    LocReg (fun (v : ParG k × (Fin l → ℝ)) ξ =>
      let p := e.atParam (clampBox e.center r v.2)
      inpM e.σ p.φ v.1 k a (zG e.mat e.tr e.σ p.φ k v.1 ξ))
      (e.limit.star k, e.center)
  moment :
    LocReg (fun (v : ParG k × (Fin l → ℝ)) ξ =>
      let p := e.atParam (clampBox e.center r v.2)
      p.ψ k (fun b => pg v.1 4 b b) (zG e.mat e.tr e.σ p.φ k v.1 ξ))
      (e.limit.star k, e.center)

lemma clampBox_continuous {a : ℕ} (c : Fin a → ℝ) (r : ℝ) :
    Continuous (clampBox c r) :=
  continuous_const.add ((RatesGen.continuous_clampM (r-1) a).comp (continuous_id.sub continuous_const))

lemma clampBox_sub_le {a : ℕ} (c x : Fin a → ℝ) {r : ℝ} (hr : 0 ≤ r) :
    ‖clampBox c r x - c‖ ≤ r := by
  unfold clampBox
  rw [add_sub_cancel_left]
  apply (pi_norm_le_iff_of_nonneg hr).2
  intro j
  rw [Real.norm_eq_abs, abs_le]
  change -r ≤ max (-((r-1)+1)) (min ((r-1)+1) ((x-c) j)) ∧
    max (-((r-1)+1)) (min ((r-1)+1) ((x-c) j)) ≤ r
  rw [show (r-1)+1 = r by ring]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

private def unstackClamped {a : ℕ} (c : Fin l → ℝ) (r : ℝ)
    (v : Fin (l + (a+a)) → ℝ) : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin a → ℝ) :=
  ((fun j => v (Fin.natAdd l (Fin.castAdd a j)), clampBox c r (fun j => v (Fin.castAdd (a+a) j))),
    fun j => v (Fin.natAdd l (Fin.natAdd a j)))

private lemma unstackClamped_continuous {a : ℕ} (c : Fin l → ℝ) (r : ℝ) :
    Continuous (unstackClamped (a := a) c r) :=
  ((continuous_pi fun _ => continuous_apply _).prodMk
    ((clampBox_continuous c r).comp (continuous_pi fun _ => continuous_apply _))).prodMk
    (continuous_pi fun _ => continuous_apply _)

private lemma cov_clamp_measurable {a : ℕ} {f : ((Fin a → ℝ) × (Fin l → ℝ)) → (Fin a → ℝ) → ℝ}
    (hf : Measurable (Function.uncurry f)) (c : Fin l → ℝ) (r : ℝ) :
    Measurable (covStack (fun θ m u => f (m, clampBox c r θ) u)) :=
  hf.comp (unstackClamped_continuous (a := a) c r).measurable

private lemma cov_clamp_regAt {a : ℕ} {f : ((Fin a → ℝ) × (Fin l → ℝ)) → (Fin a → ℝ) → ℝ}
    {c : Fin l → ℝ} {m₀ : Fin a → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ} {r : ℝ} (hr : 0 ≤ r)
    (hf : LocalRegAt f (m₀,c) z)
    (hg : ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖θ - c‖ ≤ r → |f (m,θ) u| ≤ C * (1 + ‖(m,u)‖)^p) :
    RegAt (covStack (fun θ m u => f (m, clampBox c r θ) u))
      (fun ξ => Fin.append c (Fin.append m₀ (z ξ))) := by
  obtain ⟨C, p, hC, hg⟩ := hg
  have hcenter : clampBox c r c = c := clampBox_eq (by simpa only [sub_self, norm_zero] using hr)
  refine ⟨⟨C, p, hC, ?_⟩, ?_⟩
  · intro v
    let x := unstackClamped (a := a) c r v
    have hm : ‖x.1.1‖ ≤ ‖v‖ :=
      (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => norm_le_pi_norm v (Fin.natAdd l (Fin.castAdd a j))
    have hu : ‖x.2‖ ≤ ‖v‖ :=
      (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => norm_le_pi_norm v (Fin.natAdd l (Fin.natAdd a j))
    change |f x.1 x.2| ≤ C * (1+‖v‖)^p
    refine (hg x.1.1 x.1.2 x.2 (clampBox_sub_le c _ hr)).trans ?_
    have hb : ‖(x.1.1, x.2)‖ ≤ ‖v‖ := max_le hm hu
    gcongr
  · filter_upwards [hf.continuous] with ξ hξ
    have heq : unstackClamped c r (Fin.append c (Fin.append m₀ (z ξ))) = ((m₀,c), z ξ) := by
      simp only [unstackClamped, Fin.append_left, Fin.append_right, hcenter]
    exact hξ.comp_of_eq (unstackClamped_continuous c r).continuousAt heq

private lemma ext_ptAt_self (a : ℕ) (ξ : Fin a → ℝ) :
    ptAtA e.mat e.tr e.σ e.limit.φ (e.limit.star a) a le_rfl ξ =
      Fin.append (fun b => e.limit.mstar b) (e.limit.row a ξ) := by
  have hface : (fun b : Fin a => pg (e.limit.star a) 4 b b) = fun b : Fin a => e.limit.mstar b :=
    funext fun b => pg_star4_eq e.mat e.tr e.σ e.limit.φ e.limit.ψ b.isLt
  unfold ptAtA
  rw [hface]
  simp only [Fin.castLE_refl, Spec.row] <;> rfl

/-- Extend the shared row regularity calculus from the stored slots to the joint parameter. -/
lemma extStageLocReg_of_local (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    (hg : GlobalNear e r) {k : ℕ} (hk : k ≤ e.K) : ExtStageLocReg e r k := by
  let φc := fun θ a m u => e.φ a (m, clampBox e.center r θ) u
  have hcenter : clampBox e.center r e.center = e.center :=
    clampBox_eq (by simpa only [sub_self, norm_zero] using hr.le)
  have hφc : φc e.center = e.limit.φ := by
    funext a m u
    exact congrArg (fun θ => e.φ a (m,θ) u) hcenter
  have hm : ∀ a, Measurable (covStack (fun θ => φc θ a)) :=
    fun a => cov_clamp_measurable (he.measPhi a) e.center r
  have hin : ∀ a (ha : a ≤ k), a < e.K → RegAt (covStack (fun θ => φc θ a))
      (fun ξ => Fin.append e.center (ptAtA e.mat e.tr e.σ (φc e.center) (e.limit.star k) a ha ξ)) := by
    intro a ha haK
    have hl := cov_clamp_regAt hr.le (he.inputs a haK) (hg.1 a haK)
    have hpre : RegAt (covStack (fun θ => φc θ a))
        (fun ξ => Fin.append e.center (ptAtA e.mat e.tr e.σ e.limit.φ (e.limit.star a) a le_rfl ξ)) := by
      simpa only [ext_ptAt_self, φc] using hl
    rw [hφc]
    exact covRegAt_lift e.mat e.tr e.σ (fun θ => (e.atParam θ).φ) ha e.center hpre
  have hC : CovContAt e.mat e.tr e.σ φc k (e.limit.star k, e.center) :=
    fun a ha => hin a ha.le (ha.trans_le hk)
  refine ⟨locReg_stG_cov e.mat e.tr e.σ φc hm k _ hC, ?_, ?_⟩
  · intro a ha haK
    have h := locReg_covRow_apply e.mat e.tr e.σ φc hm hC ha (hm a) (hin a ha haK)
    simpa only [inpM, dite_eq_left ha, φc, ExtSpec.atParam] using (LocReg.const (e.σ a)).mul h
  · have hl := cov_clamp_regAt hr.le (he.moments k hk) (hg.2 k hk)
    have hpre : RegAt (covStack (fun θ m u => e.ψ k (m, clampBox e.center r θ) u))
        (fun ξ => Fin.append e.center (ptAtA e.mat e.tr e.σ (φc e.center) (e.limit.star k) k le_rfl ξ)) := by
      simpa only [hφc, ext_ptAt_self] using hl
    simpa only [Fin.castLE_refl, φc, ExtSpec.atParam] using locReg_covRow_apply e.mat e.tr e.σ φc hm hC le_rfl
      (cov_clamp_measurable (he.measPsi k) e.center r) hpre

#print axioms extStageLocReg_of_local

end TensorEngine.Programs.GenX.ParamControlled
