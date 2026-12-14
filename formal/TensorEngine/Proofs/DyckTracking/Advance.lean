import TensorEngine.Proofs.DyckTracking.Menu
import TensorEngine.Proofs.DyckTracking.Noise

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k

variable (H : Step U K R k t) (b : Band U K R k t)
  {I : Type} [Countable I] {v : I → ℕ} {p : ℕ} {A ε : ℝ}

lemma choose_tol {l ε : ℝ} (hl : 0 < l) (he : 0 < ε) (D : ℝ) :
    ∃ δ : ℝ, 0 < δ ∧ δ ≤ l ∧ D * δ ≤ ε := by
  let δ := min l (ε / (|D|+1))
  have hd : 0 < δ := lt_min hl (by positivity)
  exact ⟨δ,hd,min_le_left _ _,(mul_le_mul_of_nonneg_right
    ((le_abs_self D).trans (le_add_of_nonneg_right zero_le_one)) hd.le).trans
    ((le_div_iff₀' (by positivity)).mp (min_le_right _ _))⟩

omit [Countable I] in
lemma Tariff.one (hv : Tariff I v) (j) : (1:ℝ) ≤ v j := by exact_mod_cast hv.pos j

lemma emp_meas (h : Admissible U K) (hk : k ≤ K) (i : Region U K R) (a : C)
    {f : Row k → ℝ} (hf : Measurable f) :
    Measurable fun e : StageSeed i k => emp ⟨i,e⟩ a f :=
  measurable_winAvg (width i a) fun j => hf.comp ((measurable_pi_apply j).comp (rows_meas h hk i))

include H b

private lemma leverage_cut (hA : 0 ≤ A) (p) (he : 0 < ε) :
    ∀ᶠ x in high U K R k, ∀ f : Row (k+1) → ℝ, Test U outC A p f →
      |predict x t f - common x t f| ≤ ε * floorScale x.i outC := by
  obtain ⟨D,_,hD⟩ := H.prev.energy H.old outC (b.d*(p+1))
  obtain ⟨δ,hd,hs,hc⟩ := choose_tol (lt_min (by norm_num : (0 : ℝ) < 1/2) b.low) he
    (lipCost b A p * b.S * D)
  filter_upwards [hD,H.ready hd] with x hx h f hf
  exact (leverage_error H b hA hf h hd hs hx).trans (mul_le_mul_of_nonneg_right hc (floor_pos _ _).le)

private lemma noise_cut (hv : Tariff I v) (hA : 0 ≤ A) (p) (he : 0 < ε) (s : ℕ) :
    ∃ B : ℝ≥0∞, B ≠ ⊤ ∧ ∀ᶠ x in high U K R k,
      ∀ F : I → Row (k+1) → ℝ, (∀ j, Test U outC A p (F j)) →
      stdPi (Width x.i.val) {z | ∃ j, ε * (v j : ℝ) * floorScale x.i outC ≤
        |emp (push x z) outC (F j) - predict x t (F j)|} ≤ B / (least x.i : ℝ≥0∞)^s := by
  let r := 4*(s+3)+4
  obtain ⟨D,_,hD⟩ := H.prev.energy H.old outC (r*b.d*p)
  let δ := min (1/2) b.l
  have hd : 0 < δ := lt_min (by norm_num) b.low
  refine ⟨_,tariff_finite hv s ε (momentCost b A p r * D),?_⟩
  filter_upwards [hD,H.ready hd] with x hx h F hf
  have hh := h.half (min_le_left _ _)
  let g := fun j => conditional x t (F j)
  have hc := menu_bound hv s he (least_pos x.i) (x.i.val.property outC)
    (le_outerWidth x.i.val.val outC) (P := proj x t) (project_symm _) (project_idem _) hh g
    (fun j i => conditional_meas (hf j).meas x t i) (fun j i => conditional_lp (hf j) x t i _)
    (fun j => conditional_moment b hA (hf j) h le_rfl _ hx)
  refine (measure_mono ?_).trans hc
  rintro z ⟨j,hj⟩
  exact ⟨j,hj.trans_eq (congrArg abs (centered_fiber H.link H.adm H.bound hh (hf j).reads z))⟩

/-- Only the common empirical shift and scale remain to be handled in the preceding prefix. -/
theorem Step.advance (hv : Tariff I v) (hA : 0 ≤ A)
    {F : Region U K R → I → Row (k+1) → ℝ} (hf : ∀ i j, Test U outC A p (F i j))
    {r : Region U K R → I → ℝ} (hr : ∀ i j, floorScale i outC ≤ r i j)
    (hc : Accurate v r (fun x : Sample U K R k => fun j => common x t (F x.i j) - pop x.i (F x.i j))) :
    Accurate v r (fun x : Sample U K R (k+1) => fun j => follows x outC (F x.i j)) := by
  intro ε he
  apply high_cond
  · intro i
    apply MeasurableSet.compl
    change MeasurableSet {e : StageSeed i (k+1) | ∀ j,
      |emp ⟨i,e⟩ outC (F i j) - pop i (F i j)| ≤ ε * (v j : ℝ) * r i j}
    rw [Set.ofPred_forall]
    exact MeasurableSet.iInter fun j => measurableSet_le
      ((emp_meas H.adm H.bound i outC (hf i j).meas).sub_const _).abs measurable_const
  intro s
  have hd : 0 < ε/3 := by positivity
  obtain ⟨B,hB,h⟩ := noise_cut H b hv hA p hd s
  refine ⟨B,hB,?_⟩
  filter_upwards [h,leverage_cut H b hA p hd,hc _ hd] with x hx hl hh
  refine (measure_mono ?_).trans (hx (F x.i) (hf x.i))
  intro z hz
  change ¬∀ j, |follows (push x z) outC (F x.i j)| ≤ ε * (v j : ℝ) * r x.i j at hz
  obtain ⟨j,hj⟩ := not_forall.mp hz
  refine ⟨j,le_of_not_gt fun h' => hj ?_⟩
  have hv' := hv.one j
  have h1 := (hl _ (hf x.i j)).trans
    (mul_le_mul (le_mul_of_one_le_right hd.le hv') (hr x.i j) (floor_pos _ _).le (by positivity))
  have h2 := h'.le.trans (mul_le_mul_of_nonneg_left (hr x.i j) (by positivity))
  unfold follows
  exact (abs_sub_le _ _ _).trans ((add_le_add h2 ((abs_sub_le _ _ _).trans
    (add_le_add h1 (hh j)))).trans_eq (by ring))

end TensorEngine.DyckTracking
