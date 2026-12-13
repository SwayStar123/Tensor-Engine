/- An opening coordinate is centred, even at the empirical scale. Divide out its oscillation before applying A. -/
import TensorEngine.Proofs.DyckTracking.Ordinary

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

open GenX.NonSmooth
local notation "γ" => gaussianReal 0 1

variable {p : ℕ} {A : ℝ} {w : ℕ → ℝ} {f : Row (k+1) → ℝ}

def excess (w : ℕ → ℝ) (f : Row (k+1) → ℝ) (u : Row (k+1)) :=
  (f u - drop f (Fin.init u)) / w k

private lemma excess_le (hf : Osc A p w f) (u : Row (k+1)) :
    |f u - drop f (Fin.init u)| ≤ w k * (A * (1+‖u‖)^p) := by
  let v := append (Fin.init u) 0
  have he : apart k u v := by
    intro i hi
    cases i using Fin.lastCases with
    | last => exact absurd rfl hi
    | cast j => simp [v,append,Fin.init]
  have hv : ‖v‖ ≤ ‖u‖ := (drop_norm _).trans (norm_init_le _)
  have h := hf.osc k (Nat.lt_succ_self _) u v he
  rw [Prod.norm_def,max_eq_left hv,mul_comm A,mul_assoc] at h
  exact h

omit [Fintype C] [DecidableEq C] [Nonempty C] in
private lemma excess_test (hr : Reads U outC f) (hf : Osc A p w f) :
    Test U outC A p (excess w f) := by
  refine ⟨?_,?_,fun u => ?_⟩
  · intro u v huv
    have he := hr.drop (Fin.init u) (Fin.init v) fun j => huv j.castSucc
    rw [excess,excess,he,hr u v huv]
  · exact (hf.meas.sub ((drop_meas hf.meas).comp (measurable_init _))).div_const _
  · rw [excess,abs_div,abs_of_nonneg (hf.weights _)]
    rcases (hf.weights k).eq_or_lt with h|h
    · rw [← h,div_zero]
      exact mul_nonneg hf.nonneg (by positivity)
    exact (div_le_iff₀' h).mpr (excess_le hf u)

private lemma opening_center (hf : Osc A p w f) (s : ℝ) :
    kernel 0 s (tag k f) = fun u => w k * kernel 0 s (tag k (excess w f)) u := by
  funext u
  have hm := (measurable_eg _ k).mul hf.meas
  have hp := (polyBounded_eg (k := k+1) k).mul (show PolyBounded f from ⟨_,_,hf.growth⟩)
  have hi : Integrable (fun z => tag k f (append u (0+s*z))) γ :=
    fiber_integrable (f := tag k f) hm hp u 0 s
  have hz : Integrable (fun z => s*z*drop f u) γ :=
    (((memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp)).integrable (by norm_num)).const_mul s).mul_const _
  have he (z) : w k * tag k (excess w f) (append u (0+s*z)) =
      tag k f (append u (0+s*z)) - s*z*drop f u := by
    let x := append u (0+s*z)
    have h' : w k * excess w f x = f x - drop f (Fin.init x) := by
      by_cases hw : w k = 0
      · have hb := excess_le hf x
        rw [hw,zero_mul,abs_nonpos_iff] at hb
        rw [hw,zero_mul,hb]
      · exact mul_div_cancel₀ _ hw
    change w k * (eg x k * excess w f x) = eg x k * f x - _
    rw [mul_left_comm,h']
    simp only [x,append,eg_snoc_last,zero_add,Fin.init_snoc,mul_sub]
  have h0 : ∫ z : ℝ, s*z*drop f u ∂γ = 0 := by
    rw [integral_mul_const,integral_const_mul,integral_id_gaussianReal]
    ring
  simp only [kernel,Pi.zero_apply,← integral_const_mul,he,integral_sub hi hz,h0,sub_zero]

omit [DecidableEq C] in
lemma gain_floor (i : Region U K R) (k t : ℕ) (a : C) (hw : ∀ j, 0 ≤ w j) :
    floorScale i a ≤ gain i k t a w := le_add_of_nonneg_left (budget_nonneg _ _ _ _ hw)

lemma live_opening (H : Step U K R k t) (b : Band U K R k t) (h0 : U.partners k = ∅) :
    Signed U K R (k+1) outC k := by
  intro I _ v hv A hA p F w hr hf _
  have htag (i j) : Test U outC A (p+1) (tag k (F i j)) :=
    (show Test U outC A p (F i j) from ⟨hr i j,(hf i j).meas,(hf i j).growth⟩).tagged rfl
  refine H.advance b hv hA htag (fun i j => gain_floor i _ _ _ (hf i j).weights) ?_
  let G := fun i j => tag k (excess (w i j) (F i j))
  have hg (i j) : Test U outC A (p+1) (G i j) := (excess_test (hr i j) (hf i j)).tagged rfl
  have ht : t = k := H.link.elim And.left fun h => (notMem_empty _ (h0 ▸ U.mem_partners.mpr h)).elim
  have hp (i j) : pop i (tag k (F i j)) = w i j k * pop i (G i j) := by
    rw [H.pop_kernel i (htag i j).meas ⟨_,_,(htag i j).growth⟩, H.pop_kernel i (hg i j).meas ⟨_,_,(hg i j).growth⟩,
      H.adm.first_mean i.val H.bound h0, opening_center (hf i j),pop,integral_const_mul]
    rfl
  have hc (x : Sample U K R k) (j) :
      common x t (tag k (F x.i j)) = w x.i j k * common x t (G x.i j) := by
    have he : (fun u => slopeHat x t * feature U k t u) = (0 : Row k → ℝ) := by
      funext u
      simp [feature,ht]
    rw [common, common, smoothed, smoothed,he,opening_center (hf x.i j),emp_mul]
  intro ε he
  filter_upwards [ordinary_common H b hv hA hg ε he] with x hx j
  rw [hp,hc,← mul_sub,abs_mul,abs_of_nonneg ((hf x.i j).weights _)]
  have hw := (hf x.i j).weights
  have hle : w x.i j k ≤ gain x.i (k+1) k outC (w x.i j) :=
    (budget_last _ _ _ hw).trans (le_add_of_nonneg_right (floor_pos _ _).le)
  rw [mul_comm (w x.i j k)]
  refine mul_le_mul ?_ hle (hw _) (by positivity)
  simpa only [mul_one] using hx j

end TensorEngine.DyckTracking
