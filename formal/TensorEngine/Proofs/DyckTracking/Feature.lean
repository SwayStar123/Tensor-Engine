import TensorEngine.Proofs.DyckTracking.Link

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

def span (i : Region U K R) (k t : ℕ) :=
  U.refocusSum i.val k t + floorScale i (U.skeleton.outputClass k)

omit [DecidableEq C] in
lemma span_pos (i : Region U K R) (k t) : 0 < span i k t :=
  add_pos_of_nonneg_of_pos (refocus_nonneg _ _ _ _) (floor_pos _ _)

omit [DecidableEq C] in
lemma span_bound (hk : k < K) (hR : 0 ≤ R) (t : ℕ) :
    ∃ B : ℝ, 1 ≤ B ∧ ∀ i : Region U K R, span i k t ≤ B := by
  refine ⟨Fintype.card (Refocusing U k t) * R + 1,le_add_of_nonneg_left (by positivity),fun i => ?_⟩
  exact add_le_add (refocus_upper i hk t) (floor_le _ _)

lemma emp_square (x : Sample U K R k) (a : C) (f : Row k → ℝ) :
    0 ≤ emp x a (fun u => f u ^ 2) := winAvg_nonneg _ (fun _ => sq_nonneg _)

lemma Tracks.zero (H : Tracks U K R k) {f : Row k → ℝ} {a : C} (hr : Reads U a f)
    (hm : Measurable f) (hg : PolyBounded f) (hp : Population U K R k)
    (hz : ∀ i : Region U K R, pop i (fun u => f u ^ 2) = 0) :
    ∀ᶠ x in high U K R k, emp x a (fun u => f u ^ 2) = 0 := by
  have he (i : Region U K R) : f =ᵐ[laws U K R k i] 0 := by
    have H' := hz i
    simp only [pop,sq] at H'
    have h' := (integral_eq_zero_iff_of_nonneg (fun _ => mul_self_nonneg _)
      ((hp.regular.poly i).integrable (hm.mul hm).aestronglyMeasurable (hg.mul hg))).mp H'
    exact h'.mono fun u hu => mul_self_eq_zero.mp hu
  filter_upwards [H.avoids a (fun _ => f) (fun _ => hm) (fun _ => hr) he] with x hx
  unfold emp
  rw [winAvg_congr _ (h := fun _ => 0) (fun j hj => by simp [hx j hj])]
  simp [winAvg]

lemma Tracks.square (H : Tracks U K R k) {f : Row k → ℝ} {a : C} (hr : Reads U a f)
    (hm : Measurable f) (hg : PolyBounded f) {δ : ℝ} (hd : 0 < δ) :
    ∀ᶠ x in high U K R k,
      |emp x a (fun u => f u ^ 2) - pop x.i (fun u => f u ^ 2)| ≤ δ := by
  simp only [sq]
  exact H.test (f := fun u => f u * f u) (fun u v h => congrArg₂ (· * ·) (hr u v h) (hr u v h))
    (hm.mul hm) (hg.mul hg) hd

omit [Fintype C] [Nonempty C] in
lemma Link.feature_osc (ht : Link U k t) (h : Admissible U K) (hk : k < K) :
    ∃ V d, 1 ≤ d ∧ Osc V d (touched U t) (feature U k t) := by
  rcases ht with ⟨rfl,_⟩ | ht
  · have he : feature U t t = 0 := by
      funext u
      simp [feature]
    rw [he]
    exact ⟨0,1,le_rfl,measurable_const,le_rfl,fun j => by
      unfold touched
      split <;> simp,fun _ => by simp,fun _ _ _ _ _ => by simp⟩
  obtain ⟨V,d,hd,ho⟩ := h.gate_osc (ht.1.trans hk)
  refine ⟨V,d,hd,?_⟩
  unfold feature
  simpa only [dite_eq_left ht.1] using osc_restrict ht.1.le ho

lemma opp_gram (ht : U.Opp t k) (h : Admissible U K) (hk : k < K) (i : Region U K R) :
    pop i (fun u => feature U k t u ^ 2) = pivot U i.val t := by
  let a := moving U i.val
  have he := scaled_population_gram_stage (p := a) h.borel ht.1.le hk.le (ht.1.trans hk) le_rfl le_rfl
  have he' : popGram a.σ (U.skeleton.freeze a) (lawAt U i.val t) t t = pivot U i.val t := by
    rw [popGram, pivot, VarDim.Program.pivot, qStar]
    have hn := h.no_same i.val (ht.1.trans hk)
    unfold VarDim.Program.keep at hn
    simp only [resStar,hn,sum_empty,sub_zero,sq]
    rfl
  rw [← he',he]
  simp only [popGram,pop,inp,dite_eq_left ht.1.le,a,moment_free_freeze,feature,dite_eq_left ht.1,
    moving,Pi.one_apply,one_mul,sq]
  rfl

omit [DecidableEq C] in
lemma gain_close (ht : U.Opp t k) (i : Region U K R) :
    U.edgeRatio k i.val * gain i k t inC (touched U k) = span i k t := by
  have he := budget_close ht i.val
  rw [gain,mul_add,he,span]
  congr 1
  unfold floorScale Usage.edgeRatio width
  rw [← sqrt_mul (by positivity)]
  have hn := width_pos i inC
  unfold width at hn
  congr 1
  field_simp

lemma cross_close (ht : U.Opp t k) (h : Admissible U K) (hk : k < K) (H : Tracks U K R k)
    {δ : ℝ} (hd : 0 < δ) :
    ∀ᶠ x in high U K R k, |U.edgeRatio k x.i.val * follows x inC (tag t (gate U k))| ≤ δ * span x.i k t := by
  obtain ⟨A,p,_,hg⟩ := h.gate_osc hk
  have hr := H.signed inC t ht.1 (opp_classes ht).2 (partner_first U h.simple hk ht)
    _ unit_tariff A hg.nonneg p (fun _ _ => gate U k) (fun _ _ => touched U k)
    (fun _ _ => gate_reads _ _) (fun _ _ => hg) ⟨1,fun _ _ _ => by
      unfold touched
      split <;> simp⟩ δ hd
  filter_upwards [hr] with x hx
  have he : 0 ≤ U.edgeRatio k x.i.val := sqrt_nonneg _
  rw [abs_mul,abs_of_nonneg he,← gain_close ht, mul_left_comm]
  exact mul_le_mul_of_nonneg_left (by simpa using hx ()) he

end TensorEngine.DyckTracking
