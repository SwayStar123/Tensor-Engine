/- Unaffected classes and identically null pivots have the same deterministic reduction. -/
import TensorEngine.Proofs.DyckTracking.Band

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

open GenX.NonSmooth
variable {a : C} {p : ℕ} {A : ℝ} {w : ℕ → ℝ} {f : Row (k+1) → ℝ}
local notation "γ" => gaussianReal 0 1

def drop (f : Row (k+1) → ℝ) (u : Row k) := f (append u 0)

lemma drop_meas (hf : Measurable f) : Measurable (drop f) :=
  hf.comp ((measurable_snoc _).comp (measurable_id.prodMk measurable_const))

lemma drop_norm (u : Row k) : ‖append u 0‖ ≤ ‖u‖ :=
  (Limits.norm_snoc_le u 0).trans_eq (by simp)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma Reads.drop (hf : Reads U a f) : Reads U a (drop f) := by
  intro u v h
  apply hf
  intro i
  cases i using Fin.lastCases with
  | last => simp [append]
  | cast j => simpa [append] using h j

lemma drop_growth (hA : 0 ≤ A) (hf : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p) (u) :
    |drop f u| ≤ A * (1 + ‖u‖)^p :=
  (hf _).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
    (add_le_add le_rfl (drop_norm u)) _) hA)

lemma Osc.drop (hf : Osc A p w f) : Osc A p w (drop f) := by
  refine ⟨drop_meas hf.meas,hf.nonneg,hf.weights,drop_growth hf.nonneg hf.growth,fun j hj u v huv => ?_⟩
  have he : apart j (append u 0) (append v 0) := by
    intro i
    cases i using Fin.lastCases with
    | last => simp [append]
    | cast i => simpa [append] using huv i
  refine (hf.osc _ (hj.trans (Nat.lt_succ_self _)) _ _ he).trans ?_
  rw [Prod.norm_def,Prod.norm_def]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
    (add_le_add le_rfl (max_le_max (drop_norm u) (drop_norm v))) _) (mul_nonneg hf.nonneg (hf.weights _))

lemma drop_tag {j} (hj : j < k) : drop (tag j f) = tag j (drop f) := by
  funext u
  exact congrArg (· * f (append u 0)) ((eg_snoc_lt u 0 ⟨j,hj⟩).trans (eg_of_lt u ⟨j,hj⟩).symm)

structure Skip (U : Usage C M) (K : ℕ) (R : ℝ) (k : ℕ) (a : C) : Prop where
  pop : ∀ i : Region U K R, ∀ f : Row (k+1) → ℝ, Reads U a f → ∀ u z,
    f (extend (meanAt U i.val k) (scale i k) (u,z)) = drop f u
  obs : ∀ᶠ x in high U K R (k+1), ∀ j : Fin (Width x.i.val), j.val < width x.i a →
    ∀ f : Row (k+1) → ℝ, Reads U a f → f (rows x j) = drop f (rows x.prev j)

lemma skip_other (hne : a ≠ outC) : Skip U K R k a := by
  have he (f : Row (k+1) → ℝ) (hf : Reads U a f) (u y) : f (append u y) = drop f u := by
    apply hf
    intro i
    cases i using Fin.lastCases with
    | last => exact fun hc => (hne hc.symm).elim
    | cast j => simp [append]
  refine ⟨fun _ f hf u _ => he f hf u _,Eventually.of_forall fun x j _ f hf => ?_⟩
  have hrow : rows x j = append (rows x.prev j) (GenX.colOf (rows x) k j) :=
    resGen_succ_row (mat := U.skeleton.mat) (tr := U.skeleton.tr)
      (X := U.skeleton.paddedWith .input x.i.val (fun _ => none)) x.e j
  rw [hrow]
  exact he _ hf _ _

variable (H : Step U K R k t)
include H

lemma Step.skip_zero (hz : ∀ i : Region U K R, pivot U i.val k = 0) : Skip U K R k outC := by
  constructor
  · intro i f _ u z
    obtain ⟨_,_,_,_,hs⟩ := H.next.steps k (Nat.lt_succ_self _)
    have hc := (hs.channel i).branch
    rw [hz i,sqrt_zero] at hc
    have hm := (hc.resolve_left (not_le_of_gt (hs.channel i).low)).2
    simp [extend,scale,hz i,hm,drop]
  have hg (i : Region U K R) : gate U k =ᵐ[laws U K R k i] 0 := by
    have hi := population_resStar_integrable H.adm.borel (H.adm.growth i.val) H.bound
    filter_upwards [resStar_ae_zero hi (hz i)] with u hu
    exact (H.adm.residual i.val H.bound u).symm.trans hu
  have ha := H.prev.avoids inC (fun _ => gate U k) (fun _ => H.adm.regular.1 _ H.bound)
    (fun _ => gate_reads U k) hg
  filter_upwards [high_prev.eventually ha] with x hx j hj f _
  let y := x.prev
  have he : emp y inC (fun u => gate U k u ^ 2) = 0 := by
    unfold emp
    rw [winAvg_congr _ (h := fun _ => 0) fun i hi => by simp [y,hx i hi]]
    simp [winAvg]
  have hc : emp y inC (tag t (gate U k)) = 0 := by
    unfold emp
    rw [winAvg_congr _ (h := fun _ => 0) fun i hi => by simp [y,tag,hx i hi]]
    simp [winAvg]
  have hh := active_link H.link H.adm H.bound y (lastCol x.e) ⟨j,hj⟩
  dsimp only at hh
  have hcast : Fin.castLE (le_outerWidth y.i.val.val outC) (⟨j,hj⟩ : Fin (width y.i outC)) = j := rfl
  rw [hcast,scaleHat,he,slopeHat,hc] at hh
  have hi : rows (push y (lastCol x.e)) j = rows x j :=
    congrArg (fun E => U.skeleton.resampled .input x.i.val E j) (snocCol_initCol x.e)
  rw [← hi,hh]
  simp [drop,y]

lemma Step.pop_kernel (i : Region U K R) (hf : Measurable f) (hg : PolyBounded f) :
    pop i f = pop i (kernel (meanAt U i.val k) (scale i k) f) := by
  obtain ⟨_,_,_,_,hs⟩ := H.next.steps k (Nat.lt_succ_self _)
  have : ∀ i : Region U K R, IsProbabilityMeasure (laws U K R k i) :=
    fun i => population_probability H.adm.borel H.bound.le
  exact hs.integral i hf hg

lemma Step.null_fiber (i : Region U K R) (hz : f =ᵐ[laws U K R (k+1) i] 0) :
    ∀ᵐ u ∂laws U K R k i, ∀ᵐ z ∂γ, f (extend (meanAt U i.val k) (scale i k) (u,z)) = 0 := by
  obtain ⟨_,_,_,_,hs⟩ := H.next.steps k (Nat.lt_succ_self _)
  rw [hs.next i] at hz
  have hm : Measurable (extend (meanAt U i.val k) (scale i k)) :=
    measurable_population_step (p := moving U i.val) H.adm.borel H.bound
  exact Measure.ae_ae_of_ae_prod (ae_of_ae_map hm.aemeasurable hz)

variable (S : Skip U K R k a)
include S

lemma skip_pair :
    ∀ᶠ x in high U K R (k+1), ∀ f : Row (k+1) → ℝ, Reads U a f → Measurable f → PolyBounded f →
      follows x a f = follows x.prev a (drop f) := by
  filter_upwards [S.obs] with x hx g hr hm hg
  have he : emp x a g = emp x.prev a (drop g) := winAvg_congr _ fun j hj => hx j hj g hr
  have hd : kernel (meanAt U x.i.val k) (scale x.i k) g = drop g := by
    funext u
    unfold kernel
    have h' (z) : g (append u (meanAt U x.i.val k u + scale x.i k * z)) = drop g u := S.pop x.i g hr u z
    simp [h']
  rw [follows,follows,he,H.pop_kernel _ hm hg,hd]
  rfl

lemma skip_plain : Plain U K R (k+1) a := by
  intro I _ v hv A hA p F hf ε he
  have h := H.prev.plain a v hv A hA p (fun i j => drop (F i j))
    (fun i j => ⟨(hf i j).reads.drop,drop_meas (hf i j).meas,drop_growth hA (hf i j).growth⟩) ε he
  filter_upwards [high_prev.eventually h,skip_pair H S] with x hx hg j
  have hf' := hf x.i j
  rw [hg _ hf'.reads hf'.meas ⟨_,_,hf'.growth⟩]
  exact hx j

lemma skip_avoid : Avoids U K R (k+1) a := by
  intro F hm hr hz
  have hd (i) : drop (F i) =ᵐ[laws U K R k i] 0 := by
    filter_upwards [H.null_fiber i (hz i)] with u h
    obtain ⟨z,he⟩ := h.exists
    exact (S.pop i _ (hr i) u z).symm.trans he
  have h := H.prev.avoids a _ (fun i => drop_meas (hm i)) (fun i => (hr i).drop) hd
  filter_upwards [high_prev.eventually h,S.obs] with x hx hg j hj
  exact (hg j hj _ (hr _)).trans (hx j hj)

lemma skip_signed {j : ℕ} (hj : j < k+1) (ha : U.skeleton.outputClass j = a)
    (h0 : U.partners j = ∅) : Signed U K R (k+1) a j := by
  intro I _ v hv A hA p F w hr hf hw ε he
  have hpair := skip_pair H S
  have htag (i l) : Test U a A (p+1) (tag j (F i l)) :=
    (show Test U a A p (F i l) from ⟨hr i l,(hf i l).meas,(hf i l).growth⟩).tagged ha
  rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | hje
  · have hh := H.prev.signed a j hj ha h0 v hv A hA p (fun i l => drop (F i l)) w
      (fun i l => (hr i l).drop) (fun i l => (hf i l).drop) hw ε he
    filter_upwards [high_prev.eventually hh,hpair] with x hx h l
    have hg := htag x.i l
    rw [h _ hg.reads hg.meas ⟨_,_,hg.growth⟩,drop_tag hj]
    refine (hx l).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
    change gain x.i k j a (w x.i l) ≤ _
    rw [gain,gain,budget_eq,budget_eq,sum_range_succ]
    exact add_le_add (le_add_of_nonneg_right (mul_nonneg (path_nonneg _ _ _ _) ((hf x.i l).weights _))) le_rfl
  · subst j
    filter_upwards [hpair] with x h l
    have hg := htag x.i l
    have hd : drop (tag k (F x.i l)) = fun _ => 0 := by
      funext u
      simp only [drop,tag,append,eg_snoc_last,zero_mul]
    rw [h _ hg.reads hg.meas ⟨_,_,hg.growth⟩,hd]
    simp only [follows,emp,pop,winAvg,ite_self,sum_const_zero,mul_zero,integral_zero,sub_zero,abs_zero]
    exact mul_nonneg (by positivity) (add_nonneg (budget_nonneg _ _ _ _ (hf x.i l).weights)
      (floor_pos _ _).le)

end TensorEngine.DyckTracking
