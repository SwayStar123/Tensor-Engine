/- Projected fluctuation at the fitted multiple-use kernel, uniformly in the
   entire future parameter. No independence of that parameter is assumed. -/
import TensorEngine.Proofs.DyckTracking.EmpStep
import TensorEngine.Proofs.DyckTracking.Fluctuation
import TensorEngine.Proofs.DyckTracking.Noise

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p q : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k} {A : ℝ} {F : Row (k+1) → Jet p}

local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

def sd (x : Sample U K R k) (j : Fin (width x.i outC)) := sigma x * √(1 - restrictP x j j)

def argument (x : Sample U K R k) (j : Fin (width x.i outC)) (y : ℝ) :=
  append (focus x j) (center x (focus x j) + sd x j * y)

def forecast (x : Sample U K R k) (f : Row (k+1) → ℝ) :=
  (width x.i outC : ℝ)⁻¹ * ∑ j, ∫ y, f (argument x j y) ∂γ

def branchDom (x : Sample U K R k) (A : ℝ) (q : ℕ) (j : Fin (width x.i outC)) (y : ℝ) :=
  A * (1 + ‖argument x j y‖)^q

lemma branchFam (x : Sample U K R k) (hF : PFam A q F) (j : Fin (width x.i outC)) :
    Family (fun y => F (argument x j y)) (branchDom x A q j) where
  meas a := by
    have hm : Measurable fun z : ℝ × Param p => argument x j z.1 :=
      (measurable_snoc _).comp (measurable_const.prodMk
        (measurable_const.add (measurable_const.mul measurable_fst)))
    exact (hF.meas a).comp (hm.prodMk measurable_snd)
  ac y := (hF.reg _).along
  bound y a z hz := hF.growth _ a z hz

lemma dom_meas (x : Sample U K R k) (A : ℝ) (q : ℕ) (j : Fin (width x.i outC)) :
    Measurable (branchDom x A q j) := by
  have hm : Measurable (argument x j) :=
    (measurable_snoc _).comp (measurable_const.prodMk
      (measurable_const.add (measurable_const.mul measurable_id)))
  exact measurable_const.mul ((measurable_const.add hm.norm).pow_const _)

lemma dom_lp (x : Sample U K R k) (A : ℝ) (q : ℕ) (j : Fin (width x.i outC)) (r : ℕ) :
    MemLp (branchDom x A q j) r γ := by
  let f (z : Row (k+1)) := A * (1 + ‖z‖)^q
  have hf : Measurable f := by
    unfold f
    fun_prop
  have hp : PolyBounded f := ⟨|A|, q, fun z => by
    unfold f
    rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (1 + ‖z‖)^q)]⟩
  exact affine_snoc_test_memLp hf hp _ _ _ r

lemma Basis.on_fiber (hb : Basis x) (hlev : ∀ j, restrictP x j j ≤ 1/2)
    {f : Row (k+1) → ℝ} (hr : Reads U outC f) (z : Row (Width x.i.val)) (j : Fin (width x.i outC)) :
    f (rows (push x z) (Fin.castLE (le_outerWidth _ outC) j)) =
      f (argument x j ((projStd (restrictP x) *ᵥ trim (le_outerWidth _ _) z) j)) := by
  erw [hb.active z j]
  exact standardized_row j _ ((hlev j).trans_lt (by norm_num)) hr (center_reads x) (sigma x)

lemma Basis.fiber (hb : Basis x) (hlev : ∀ j, restrictP x j j ≤ 1/2)
    {f : Row (k+1) → ℝ} (hr : Reads U outC f) (z : Row (Width x.i.val)) :
    emp (push x z) outC f - forecast x f =
      deviation (restrictP x) (fun j y => f (argument x j y)) (trim (le_outerWidth _ _) z) := by
  unfold emp forecast deviation
  erw [winAvg_eq (le_outerWidth x.i.val.val outC), sum_sub_distrib, mul_sub]
  refine congrArg (· - _) (congrArg ((width x.i outC : ℝ)⁻¹ * ·) (sum_congr rfl fun j _ => ?_))
  exact hb.on_fiber hlev hr z j

def discrepancy (x : Sample U K R k) (F : Row (k+1) → Jet p) (z : Row (Width x.i.val)) :=
  ⨆ y : {y : Param p // inside y}, |emp (push x z) outC (fun u => F u (base p) y) -
    forecast x (fun u => F u (base p) y)|

/-- Uniform projected fluctuation for every test of a cube, under arbitrary
reuse and zero pivots. The rate uses the minimum width, not the padded width. -/
theorem Basis.local_floor (hb : Basis x) (hlev : ∀ j, restrictP x j j ≤ 1/2)
    (hF : PFam A q F) (hr : ∀ y, inside y → Reads U outC fun u => F u (base p) y)
    (s : ℕ) {η Mo : ℝ} (hη : 0 < η)
    (hm : ∑ j, ∫ y, branchDom x A q j y ^ (4*s+4) ∂γ ≤ width x.i outC * Mo) :
    stdPi (Width x.i.val) {z | η * floorScale x.i outC ≤ discrepancy x F z} ≤
      ENNReal.ofReal ((boundedCost p (2*s) / η^(4*s) + tailCost p * Mo / η^2) / (least x.i : ℝ)^s) := by
  let G := fun j y => F (argument x j y)
  let N := le_outerWidth x.i.val.val outC
  have he (z) : discrepancy x F z =
      ⨆ y : {y : Param p // inside y}, |fieldAvg (restrictP x) G (trim N z) (base p) y| :=
    congrArg iSup (funext fun y => congrArg abs (hb.fiber hlev (hr y y.2) z))
  simp_rw [he]
  refine (Measure.le_map_apply (μ := stdPi (Width x.i.val)) (f := trim N)
    (measurable_pi_iff.mpr fun _ => measurable_pi_apply _).aemeasurable
    {e | η * floorScale x.i outC ≤ ⨆ y : {y : Param p // inside y}, |fieldAvg (restrictP x) G e (base p) y|}).trans ?_
  unfold trim
  rw [stdPi_map_castLE]
  exact projected_floor (restrictP_symm x) hb.idem hlev (x.i.val.property _) (least_pos x.i)
    (branchFam x hF) (dom_meas x A q) s (fun j => dom_lp x A q j _) hm hη

end TensorEngine.DyckTracking.Empirical
