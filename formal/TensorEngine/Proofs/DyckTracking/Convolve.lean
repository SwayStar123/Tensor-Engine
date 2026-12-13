/- Split off a fixed positive noise variance. The remaining small mean increment and the change of
   scale now pass through a single additional Gaussian transition with baseline mean zero. -/
import TensorEngine.Proofs.DyckTracking.Increment
import TensorEngine.Proofs.DyckTracking.Opening

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

open scoped Convolution

variable {p d : ℕ} {w r : ℕ → ℝ} {f : Row (k+1) → ℝ} {X : Row k → ℝ}
  {V A s l : ℝ}

def combine (x : Row (k+2)) : Row (k+1) :=
  append (Fin.init (Fin.init x)) (x (Fin.last k).castSucc + x (Fin.last (k+1)))

def extendWeight (k : ℕ) (w : ℕ → ℝ) (j : ℕ) := if j = k+1 then w k else w j

lemma combine_norm (x : Row (k+2)) : ‖combine x‖ ≤ 3 * ‖x‖ := by
  refine (Limits.norm_snoc_le _ _).trans ?_
  have hi := (norm_init_le (Fin.init x : Row (k+1))).trans (norm_init_le x)
  have he (j) : |x j| ≤ ‖x‖ := (norm_eq_abs _).symm.trans_le (norm_le_pi_norm x j)
  linarith [abs_add_le (x (Fin.last k).castSucc) (x (Fin.last (k+1))),
    he (Fin.last k).castSucc, he (Fin.last (k+1))]

lemma combine_apart {j : ℕ} {u v : Row (k+2)} (h : apart j u v) :
    apart (if j = k+1 then k else j) (combine u) (combine v) := by
  intro i hi
  cases i using Fin.lastCases with
  | last =>
    simp only [combine,append,Fin.snoc_last]
    simp only [Fin.val_last] at hi
    rw [h (Fin.last k).castSucc (by
      simp
      split at hi <;> omega),
      h (Fin.last (k+1)) (by
      simp
      split at hi <;> omega)]
  | cast i =>
    simp only [combine,append,Fin.snoc_castSucc,Fin.init]
    simp only [Fin.val_castSucc] at hi
    exact h i.castSucc.castSucc (by
      simp
      split at hi <;> omega)

lemma Osc.combine (hf : Osc A p w f) :
    Osc (A*3^p) p (extendWeight k w) (f ∘ combine) := by
  have ha := hf.nonneg
  have hm : Measurable (DyckTracking.combine (k := k)) :=
    (measurable_snoc _).comp (((measurable_init _).comp (measurable_init _)).prodMk
      ((measurable_pi_apply _).add (measurable_pi_apply _)))
  refine ⟨hf.meas.comp hm,by positivity,fun j => ?_,fun u => ?_,fun j hj u v huv => ?_⟩
  · unfold extendWeight
    split <;> exact hf.weights _
  · rw [mul_assoc, ← mul_pow]
    exact (hf.growth _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀
      (by positivity) (by linarith [combine_norm u]) _) ha)
  · let i := if j = k+1 then k else j
    have hi : i < k+1 := by
      unfold i
      split <;> omega
    have he : extendWeight k w j = w i := by simp [extendWeight,i,apply_ite w]
    have hn : ‖(DyckTracking.combine u,DyckTracking.combine v)‖ ≤ 3 * ‖(u,v)‖ := by
      rw [Prod.norm_def,Prod.norm_def]
      exact max_le ((combine_norm u).trans (mul_le_mul_of_nonneg_left (le_max_left _ _) (by norm_num)))
        ((combine_norm v).trans (mul_le_mul_of_nonneg_left (le_max_right _ _) (by norm_num)))
    rw [he,mul_right_comm A,mul_assoc,← mul_pow]
    exact (hf.osc i hi _ _ (combine_apart huv)).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) (mul_nonneg ha (hf.weights _)))

lemma Osc.init (hx : Osc V d r X) :
    Osc V d r (fun z : Row (k+1) => X (Fin.init z)) := by
  refine ⟨hx.meas.comp (measurable_init _),hx.nonneg,hx.weights,fun u => ?_,fun j hj u v huv => ?_⟩
  · exact (hx.growth _).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (norm_init_le u)) _) hx.nonneg)
  have hn := mul_nonneg hx.nonneg (hx.weights j)
  rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | he
  · refine (hx.osc j hj _ _ (fun i hi => huv i.castSucc hi)).trans ?_
    rw [Prod.norm_def,Prod.norm_def]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (max_le_max (norm_init_le u) (norm_init_le v))) _) hn
  · have eq : (Fin.init u : Row k) = Fin.init v := funext fun i =>
      huv i.castSucc (by simpa [he] using i.isLt.ne)
    rw [eq,sub_self,abs_zero]
    positivity

def residual (l s : ℝ) := √(s^2-l^2)

lemma residual_bounds (hl : 0 < l) (hs : 2*l ≤ s) :
    l ≤ residual l s ∧ residual l s ≤ s ∧ (residual l s)^2 = s^2-l^2 := by
  have he : residual l s ^ 2 = s^2-l^2 := sq_sqrt (by nlinarith)
  have hn : 0 ≤ residual l s := sqrt_nonneg _
  exact ⟨by nlinarith, by nlinarith,he⟩

lemma residual_gap {S s' : ℝ} (hl : 0 < l) (hs : 2*l ≤ s) (hs' : 2*l ≤ s')
    (hu : s ≤ S) (hu' : s' ≤ S) :
    |residual l s - residual l s'| ≤ S/l * |s-s'| := by
  have h := abs_sqrt_sub_sqrt_le (a := s^2-l^2) (b := s'^2-l^2) hl (by nlinarith) (by nlinarith)
  rw [sub_sub_sub_cancel_right,sq_sub_sq s s',abs_mul,abs_of_pos (by linarith : 0 < s+s')] at h
  refine h.trans ?_
  rw [div_le_iff₀ (by positivity)]
  field_simp
  nlinarith [abs_nonneg (s-s')]

local notation "γ" => gaussianReal 0 1
lemma kernel_split (hf : Measurable f) (hg : PolyBounded f) (hl : 0 < l) (hs : 2*l ≤ s)
    (m m' : Row k → ℝ) (u : Row k) :
    kernel (fun z => m z + m' z) s f u =
      kernel m l (kernel (fun z => m' (Fin.init z)) (residual l s) (f ∘ combine)) u := by
  let g := fun y => f (append u y)
  have hm : Measurable g := hf.comp ((measurable_snoc _).comp (measurable_const.prodMk measurable_id))
  let a := fun z => m u + l*z
  let b := fun z => m' u + residual l s*z
  let c := fun z => m u + m' u + s*z

  have he : ((γ).map a) ∗ ((γ).map b) = (γ).map c := by
    unfold a b c
    rw [map_affine_gaussianReal,map_affine_gaussianReal,gaussianReal_conv_gaussianReal,map_affine_gaussianReal]
    congr 1
    ext
    simp only [NNReal.coe_add,coe_toNNReal _ (sq_nonneg _)]
    rw [(residual_bounds hl hs).2.2]
    ring
  have hi : Integrable g (((γ).map a) ∗ ((γ).map b)) := by
    rw [he]
    exact (integrable_map_measure hm.aestronglyMeasurable (by
      unfold c
      fun_prop)).mpr
      (fiber_integrable hf hg _ _ _)
  have ha : Measurable a := by
    unfold a
    fun_prop
  have hb : Measurable b := by
    unfold b
    fun_prop
  have hc : Measurable c := by
    unfold c
    fun_prop
  have hgm : Measurable (fun x : ℝ × ℝ => g (x.1+x.2)) := hm.comp (measurable_fst.add measurable_snd)
  change ∫ z, g (c z) ∂γ = _
  rw [← integral_map hc.aemeasurable hm.aestronglyMeasurable,← he,integral_conv hi,
    integral_map ha.aemeasurable hgm.stronglyMeasurable.integral_prod_right'.aestronglyMeasurable]
  refine integral_congr_ae (ae_of_all _ fun z => ?_)
  dsimp only
  rw [integral_map hb.aemeasurable
    (show Measurable (fun y => g (a z+y)) from hm.comp (measurable_const.add measurable_id)).aestronglyMeasurable]
  simp [kernel,combine,append,g,a,b]

end TensorEngine.DyckTracking
