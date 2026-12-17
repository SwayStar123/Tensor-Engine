/- The supremum of a cube family that is continuous in the parameter reduces to a countable dense subset, so its events
are measurable. -/
import TensorEngine.Proofs.DyckTracking.Stability
import TensorEngine.Proofs.DyckTracking.LocalEvent

open MeasureTheory ProbabilityTheory Set Real

noncomputable section

namespace TensorEngine.DyckTracking

variable {p : ℕ}

lemma isCompact_inside : IsCompact {y : Param p | inside y} := by
  have : {y : Param p | inside y} = Set.pi univ fun _ => Icc (0 : ℝ) 1 := by
    ext y
    simp only [inside, mem_ofPred_eq, mem_pi, mem_univ, true_implies]
  rw [this]
  exact isCompact_univ_pi fun _ => isCompact_Icc

/-- A regular jet bounded on the cube is continuous there. -/
lemma JReg.continuousOn {J : Jet p} (hJ : JReg J) {Φ : ℝ} (hb : ∀ a x, inside x → |J a x| ≤ Φ) :
    ContinuousOn (J (base p)) {x | inside x} := by
  have hΦ : 0 ≤ Φ := (abs_nonneg _).trans (hb (base p) 0 inside_zero)
  refine (LipschitzOnWith.of_dist_le_mul (K := (p * Φ).toNNReal) fun x hx x' hx' => ?_).continuousOn
  rw [Real.dist_eq, Real.coe_toNNReal _ (by positivity)]
  exact hJ.lipschitz hb hx hx' (d := dist x x') fun i => by
    rw [← Real.dist_eq]
    exact dist_le_pi_dist x x' i

/-- The supremum over the cube of a family continuous in the parameter is a countable supremum. -/
lemma measurable_cubeSup {Z : Type*} [MeasurableSpace Z] {g : Z → Param p → ℝ}
    (hm : ∀ y, Measurable fun z => g z y) (hc : ∀ z, ContinuousOn (g z) {y | inside y}) :
    Measurable fun z => ⨆ y : {y : Param p // inside y}, g z y := by
  obtain ⟨D, hDc, hDd⟩ := TopologicalSpace.exists_countable_dense {y : Param p // inside y}
  have hS : Nonempty {y : Param p // inside y} := ⟨⟨0, inside_zero⟩⟩
  have : Countable D := hDc.to_subtype
  have hne : Nonempty D := (hDd.nonempty_iff.mpr hS).to_subtype
  have hbdd (z) : BddAbove (Set.range fun y : {y : Param p // inside y} => g z y) := by
    have := (isCompact_inside (p := p)).bddAbove_image (hc z)
    convert this using 1
    ext r
    simp
  have heq (z) : (⨆ y : {y : Param p // inside y}, g z y) = ⨆ d : D, g z d := by
    refine le_antisymm (ciSup_le fun y => ?_) (ciSup_le fun d => le_ciSup (hbdd z) d.1)
    have hcont : Continuous fun y : {y : Param p // inside y} => g z y :=
      (continuousOn_iff_continuous_domRestrict.mp (hc z))
    have hcl : IsClosed {y : {y : Param p // inside y} | g z y ≤ ⨆ d : D, g z d} :=
      isClosed_le hcont continuous_const
    have hsub : D ⊆ {y | g z y ≤ ⨆ d : D, g z d} := fun d hd =>
      le_ciSup ((hbdd z).mono (by rintro _ ⟨e, rfl⟩; exact ⟨e.1, rfl⟩)) (⟨d, hd⟩ : D)
    have := closure_minimal hsub hcl
    rw [hDd.closure_eq] at this
    exact this (mem_univ y)
  simp only [heq]
  exact Measurable.iSup fun d => hm d.1.1

/-- The sublevel events of a cube supremum are measurable. -/
lemma measurableSet_cubeSup_le {Z : Type*} [MeasurableSpace Z] {g : Z → Param p → ℝ}
    (hm : ∀ y, Measurable fun z => g z y) (hc : ∀ z, ContinuousOn (g z) {y | inside y}) (thr : ℝ) :
    MeasurableSet {z | thr ≤ ⨆ y : {y : Param p // inside y}, g z y} :=
  measurableSet_le measurable_const (measurable_cubeSup hm hc)

section Local

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k t : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {A : ℝ} {q : ℕ} {F : Row (k+1) → Jet p}
local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

lemma PFam.continuousOn_row {r : ℕ} {G : Row r → Jet p} (hG : PFam A q G) (u : Row r) :
    ContinuousOn (G u (base p)) {y | inside y} :=
  (hG.reg u).continuousOn fun a y hy => hG.growth u a y hy

lemma emp_continuousOn {r : ℕ} {G : Row r → Jet p} (hG : PFam A q G) (x : Sample U K R r) (c : C) :
    ContinuousOn (fun y => emp x c fun u => G u (base p) y) {y | inside y} := by
  simp only [emp, winAvg]
  refine continuousOn_const.mul (continuousOn_finsetSum _ fun j _ => ?_)
  split_ifs
  · exact hG.continuousOn_row _
  · exact continuousOn_const

/-- The fitted prediction of a parametrised test is continuous in the parameter. -/
lemma predict_continuousOn (hF : PFam A q F) (hr : ∀ a y, inside y → Reads U outC fun u => F u a y) (x : Sample U K R k)
    (t : ℕ) : ContinuousOn (fun y => predict x t fun u => F u (base p) y) {y | inside y} := by
  have hA := hF.nonneg
  refine continuousOn_const.mul (continuousOn_finsetSum _ fun j _ => ?_)
  have fam := family_branch (t := t) x hF hr j
  refine continuousOn_of_dominated (bound := conditional x t (dom U outC A q) j) (fun y hy => ?_)
    (fun y hy => Filter.Eventually.of_forall fun v => ?_) ?_ (Filter.Eventually.of_forall fun v => ?_)
  · exact (conditional_meas (hF.at (base p) hy).1 x t j).aestronglyMeasurable
  · exact (Real.norm_eq_abs _).trans_le (fam.bound v (base p) y hy)
  · exact memLp_one_iff_integrable.mp (by simpa using conditional_lp (dom_test (q := q) hA) x t j 1)
  · exact hF.continuousOn_row _

section Joint

variable (h : Admissible U K) (hk : k < K) (ht : Link U k t) (i : Region U K R)
include h hk ht

omit ht in
lemma measurable_rows (j : Fin (Width i.val)) : Measurable fun e : StageSeed i k => rows (⟨i, e⟩ : Sample U K R k) j :=
  (measurable_pi_apply j).comp (rows_meas h hk.le i)

omit [Fintype C] [Nonempty C] in
/-- A feature is jointly measurable in the row and the scalars. -/
lemma measurable_feature : Measurable fun p : Row k × Row L => feature U k t p.2 p.1 := by
  unfold feature
  by_cases htk : t < k
  · simp only [htk, dite_true]
    exact (h.borel.1.1 t (htk.trans hk)).comp
      (((GenX.measurable_restrRow htk.le).comp measurable_fst).prodMk measurable_snd)
  · simp only [htk, dite_false]
    exact measurable_const

omit ht in
/-- A gate is jointly measurable in the row and the scalars. -/
lemma measurable_gate_pair : Measurable fun p : Row k × Row L => gate U k p.1 p.2 := h.borel.1.1 k hk

omit ht hk in
/-- The empirical scalars of the seed are measurable. -/
lemma measurable_thetaHat (hk : k ≤ K) : Measurable fun e : StageSeed i k => thetaHat (⟨i, e⟩ : Sample U K R k) :=
  (measurable_window_scalars h.borel i.val (Width i.val) k).comp (rows_meas h hk i)

omit ht in
/-- The average over a class of a test that is jointly measurable in the seed and the row is measurable. -/
lemma emp_meas_joint (a : C) {F : StageSeed i k → Row k → ℝ}
    (hF : Measurable fun p : StageSeed i k × Row k => F p.1 p.2) :
    Measurable fun e : StageSeed i k => emp (⟨i, e⟩ : Sample U K R k) a (F e) :=
  measurable_winAvg (width i a) fun j => hF.comp (measurable_id.prodMk ((measurable_rows h hk i j)))

/-- The feature at the empirical scalars of a row of the seed is measurable. -/
lemma measurable_featureHat (j : Fin (Width i.val)) :
    Measurable fun e : StageSeed i k => feature U k t (thetaHat (⟨i, e⟩ : Sample U K R k))
      (rows (⟨i, e⟩ : Sample U K R k) j) :=
  (measurable_feature h hk ht).comp (((measurable_rows h hk i j)).prodMk (measurable_thetaHat h i hk.le))

lemma measurable_slopeHat : Measurable fun e : StageSeed i k => slopeHat (⟨i, e⟩ : Sample U K R k) t := by
  have hf := measurable_feature h hk ht
  have hg := measurable_gate_pair h hk
  unfold slopeHat empiricalD
  have h1 := emp_meas_joint h hk i (U.skeleton.inputClass k)
    (F := fun e u => tag t (fun u => gate U k u (thetaHat (⟨i, e⟩ : Sample U K R k))) u)
    ((measurable_eg k t).comp measurable_snd |>.mul (hg.comp (measurable_snd.prodMk
      ((measurable_thetaHat h i hk.le).comp measurable_fst))))
  have h2 := emp_meas_joint h hk i (U.skeleton.outputClass k)
    (F := fun e u => feature U k t (thetaHat (⟨i, e⟩ : Sample U K R k)) u ^ 2)
    ((hf.comp (measurable_snd.prodMk ((measurable_thetaHat h i hk.le).comp measurable_fst))).pow_const 2)
  exact (h1.const_mul (U.edgeRatio k i.val)).div h2

omit ht in
lemma measurable_scaleHat : Measurable fun e : StageSeed i k => scaleHat (⟨i, e⟩ : Sample U K R k) := by
  unfold scaleHat
  exact (emp_meas_joint h hk i _ (F := fun e u => gate U k u (thetaHat (⟨i, e⟩ : Sample U K R k)) ^ 2)
    ((measurable_gate_pair h hk).comp (measurable_snd.prodMk ((measurable_thetaHat h i hk.le).comp measurable_fst))
      |>.pow_const 2)).sqrt

lemma measurable_projDiag (j : Fin (width i outC)) :
    Measurable fun e : StageSeed i k => proj (⟨i, e⟩ : Sample U K R k) t j j := by
  have hg (a : Fin (Width i.val)) := measurable_featureHat h hk ht i a
  unfold proj project trim
  simp only [Matrix.of_apply]
  have hj := hg (Fin.castLE (le_outerWidth _ _) j)
  exact (hj.mul hj).div
    (Finset.measurable_sum Finset.univ fun a _ => (hg (Fin.castLE (le_outerWidth _ _) a)).pow_const 2)

lemma measurable_rowScale (j : Fin (width i outC)) :
    Measurable fun e : StageSeed i k => rowScale (⟨i, e⟩ : Sample U K R k) t j :=
  (measurable_scaleHat h hk i).mul ((measurable_const.sub (measurable_projDiag h hk ht i j)).sqrt)

omit ht in
lemma measurable_focus (j : Fin (width i outC)) :
    Measurable fun e : StageSeed i k => focus (⟨i, e⟩ : Sample U K R k) j :=
  (measurable_mask (P := U.skeleton) outC).comp (measurable_rows h hk i (Fin.castLE (le_outerWidth _ _) j))

/-- For a measurable test the fitted prediction is measurable in the earlier sample. -/
lemma measurable_predict {f : Row (k+1) → ℝ} (hf : Measurable f) :
    Measurable fun e : StageSeed i k => predict (⟨i, e⟩ : Sample U K R k) t f := by
  have hj (j : Fin (width i outC)) : Measurable fun e : StageSeed i k =>
      ∫ y, conditional (⟨i, e⟩ : Sample U K R k) t f j y ∂γ := by
    refine (StronglyMeasurable.integral_prod_right' (f := fun ey : StageSeed i k × ℝ =>
      conditional (⟨i, ey.1⟩ : Sample U K R k) t f j ey.2) ?_).measurable
    have hfs : Measurable (Prod.fst : StageSeed i k × ℝ → StageSeed i k) := measurable_fst
    have hfo := (measurable_focus h hk i j).comp hfs
    have h1 := ((measurable_slopeHat h hk ht i).comp hfs).mul ((measurable_feature h hk ht).comp
      (hfo.prodMk ((measurable_thetaHat h i hk.le).comp hfs)))
    have h2 := ((measurable_rowScale h hk ht i j).comp hfs).mul
      (measurable_snd (α := StageSeed i k) (β := ℝ))
    have hmean := h1.add h2
    exact (hf.comp ((measurable_snoc k).comp (hfo.prodMk hmean))).stronglyMeasurable
  unfold predict
  exact (Finset.measurable_sum Finset.univ fun j _ => hj j).const_mul ((width i outC : ℝ)⁻¹)

/-- The cube event of `local_floor` is jointly measurable in the earlier seeds and the new column. -/
theorem measurableSet_local_bad_joint (hF : PFam A q F) (hr : ∀ a y, inside y → Reads U outC fun u => F u a y)
    (thr : ℝ) :
    MeasurableSet {ez : StageSeed i k × Row (Width i.val) | thr ≤ ⨆ y : {y : Param p // inside y},
      |emp (push (⟨i, ez.1⟩ : Sample U K R k) ez.2) outC (fun u => F u (base p) y) -
        predict (⟨i, ez.1⟩ : Sample U K R k) t (fun u => F u (base p) y)|} := by
  have hy (y : Param p) : Measurable fun u : Row (k+1) => F u (base p) y :=
    (hF.meas (base p)).comp (measurable_id.prodMk measurable_const)
  have h1 (y : Param p) : Measurable fun ez : StageSeed i k × Row (Width i.val) =>
      emp (push (⟨i, ez.1⟩ : Sample U K R k) ez.2) outC (fun u => F u (base p) y) :=
    (emp_meas h hk i outC (hy y)).comp (measurable_snocCol _ _)
  have h2 (y : Param p) : Measurable fun ez : StageSeed i k × Row (Width i.val) =>
      predict (⟨i, ez.1⟩ : Sample U K R k) t (fun u => F u (base p) y) :=
    (measurable_predict h hk ht i (hy y)).comp measurable_fst
  have hc (ez : StageSeed i k × Row (Width i.val)) : ContinuousOn (fun y : Param p =>
      |emp (push (⟨i, ez.1⟩ : Sample U K R k) ez.2) outC (fun u => F u (base p) y) -
        predict (⟨i, ez.1⟩ : Sample U K R k) t (fun u => F u (base p) y)|) {y | inside y} :=
    continuous_abs.comp_continuousOn
      ((emp_continuousOn hF (push (⟨i, ez.1⟩ : Sample U K R k) ez.2) outC).sub
        (predict_continuousOn hF hr (⟨i, ez.1⟩ : Sample U K R k) t))
  exact measurableSet_cubeSup_le (Z := StageSeed i k × Row (Width i.val)) (fun y => ((h1 y).sub (h2 y)).abs) hc thr

end Joint

end Local

end TensorEngine.DyckTracking
