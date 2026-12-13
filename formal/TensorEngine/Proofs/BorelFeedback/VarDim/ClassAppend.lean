import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments
import TensorEngine.Proofs.BorelFeedback.VarDim.RatioNull

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales} {c : C}

private def classCastSucc (i : ↑(classPos P p k c)) : ↑(classPos P p (k+1) c) :=
  ⟨i.val.castSucc, by simpa [classPos,Program.pos, positiveSlots] using i.property⟩

private def classLast (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) :
    ↑(classPos P p (k+1) c) :=
  ⟨Fin.last k,by simp [classPos,Program.pos, positiveSlots,hp,hc]⟩

private def classEarlier (i : ↑(classPos P p (k+1) c)) (hi : i.val.val < k) :
    ↑(classPos P p k c) :=
  ⟨⟨i.val.val,hi⟩, by simpa [classPos,Program.pos, positiveSlots] using i.property⟩

private def classSuccIndex (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) :
    Fin (Fintype.card ↑(classPos P p k c)+1) ≃ ↑(classPos P p (k+1) c) where
  toFun := Fin.lastCases (classLast hp hc)
    (fun i => classCastSucc ((Fintype.equivFin ↑(classPos P p k c)).symm i))
  invFun i := if h : i.val.val < k then (Fintype.equivFin ↑(classPos P p k c) (classEarlier i h)).castSucc
    else Fin.last _
  left_inv i := by
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [classLast]
    · simp [classCastSucc,classEarlier]
  right_inv i := by
    by_cases h : i.val.val < k
    · simp only [dite_eq_left h, Fin.lastCases_castSucc, Equiv.symm_apply_apply]
      rfl
    · simp only [dite_eq_right h, Fin.lastCases_last]
      apply Subtype.ext
      apply Fin.ext
      change k = i.val.val
      exact le_antisymm (Nat.le_of_not_gt h) (Nat.le_of_lt_succ i.val.isLt)

private def classAppendReindex (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) :
    Fin (Fintype.card ↑(classPos P p k c)+1) ≃ Fin (Fintype.card ↑(classPos P p (k+1) c)) :=
  (classSuccIndex hp hc).trans (Fintype.equivFin ↑(classPos P p (k+1) c))

/-- A positive output appends just one coordinate to its own active class. -/
def classPositiveSplit (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) :
    Row (Fintype.card ↑(classPos P p (k+1) c)) ≃ᵐ Row (Fintype.card ↑(classPos P p k c)) × ℝ :=
  ((MeasurableEquiv.piCongrLeft (fun _ => ℝ) (classAppendReindex hp hc).symm).trans
    (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last _))).trans MeasurableEquiv.prodComm

private lemma classAppendReindex_apply (hp : 0 < P.pivot p k) (hc : P.outputClass k = c)
    (u : Row (Fintype.card ↑(classPos P p (k+1) c))) (j : Fin (Fintype.card ↑(classPos P p k c)+1)) :
    MeasurableEquiv.piCongrLeft (fun _ => ℝ) (classAppendReindex hp hc).symm u j =
      u (classAppendReindex hp hc j) := by
  simpa only [Equiv.symm_apply_apply] using
    (MeasurableEquiv.piCongrLeft_apply_apply (classAppendReindex hp hc).symm (β := fun _ => ℝ)
      u (classAppendReindex hp hc j))

lemma classPositiveSplit_pick (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) (u : Row (k+1)) :
    classPositiveSplit hp hc (pick (classPos P p (k+1) c) u) =
      (pick (classPos P p k c) (Fin.init u),u (Fin.last k)) := by
  apply Prod.ext
  · funext i
    change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (classAppendReindex hp hc).symm
      (pick (classPos P p (k+1) c) u) ((Fin.last _).succAbove i) = _
    rw [Fin.succAbove_last,classAppendReindex_apply]
    simp [classAppendReindex,classSuccIndex,classCastSucc,pick,Fin.init]
  · change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (classAppendReindex hp hc).symm
      (pick (classPos P p (k+1) c) u) (Fin.last _) = _
    rw [classAppendReindex_apply]
    simp [classAppendReindex,classSuccIndex,classLast,pick]

/-- Reindex a live-prefix row with its last coordinate appended to the full class selection. -/
def classPositiveJoin (hp : 0 < P.pivot p k) (hc : P.outputClass k = c)
    (u : Row (Fintype.card ↑(classPos P p k c)+1)) : Row (Fintype.card ↑(classPos P p (k+1) c)) :=
  fun i => u ((classAppendReindex hp hc).symm i)

lemma measurable_classPositiveJoin (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) :
    Measurable (classPositiveJoin hp hc) :=
  measurable_pi_iff.2 fun i => measurable_pi_apply _

lemma norm_classPositiveJoin_le (hp : 0 < P.pivot p k) (hc : P.outputClass k = c)
    (u : Row (Fintype.card ↑(classPos P p k c)+1)) : ‖classPositiveJoin hp hc u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _

lemma classPositiveSplit_join (hp : 0 < P.pivot p k) (hc : P.outputClass k = c)
    (u : Row (Fintype.card ↑(classPos P p k c))) (y : ℝ) :
    classPositiveSplit hp hc (classPositiveJoin hp hc (Fin.snoc u y)) = (u,y) := by
  apply Prod.ext
  · funext i
    change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (classAppendReindex hp hc).symm
      (classPositiveJoin hp hc (Fin.snoc u y)) ((Fin.last _).succAbove i) = _
    simp only [Fin.succAbove_last,classAppendReindex_apply,classPositiveJoin,Equiv.symm_apply_apply,Fin.snoc_castSucc]
  · change MeasurableEquiv.piCongrLeft (fun _ => ℝ) (classAppendReindex hp hc).symm
      (classPositiveJoin hp hc (Fin.snoc u y)) (Fin.last _) = _
    simp only [classAppendReindex_apply,classPositiveJoin,Equiv.symm_apply_apply,Fin.snoc_last]

lemma pick_classPositive_snoc (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) (u : Row k) (y : ℝ) :
    pick (classPos P p (k+1) c) (Fin.snoc u y) =
      classPositiveJoin hp hc (Fin.snoc (pick (classPos P p k c) u) y) := by
  apply (classPositiveSplit hp hc).injective
  rw [classPositiveSplit_pick,classPositiveSplit_join,Fin.init_snoc,Fin.snoc_last]

/-- The reduced population section at a positive class append has the same null sets as
    an independent Gaussian extension of the earlier retained class coordinates. -/
lemma class_append_sameNull (hB : P.jointBorel K) (hk : k < K)
    (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) :
    SameNull ((classPosLaw P p (k+1) c).map (classPositiveSplit hp hc))
      ((classPosLaw P p k c).prod (gaussianReal 0 1)) := by
  let μ := (P.pop p k).law
  let ν := gaussianReal 0 1
  let T := stepRow P.mat P.tr p.σ (P.freeze p) p.γ μ
  let U := pick (classPos P p k c)
  let m := meanStar P.mat P.tr p.σ (P.freeze p) p.γ μ
  let s := √(P.pivot p k)
  have hT : Measurable T := measurable_population_step hB hk
  have hU : Measurable U := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hm : Measurable m := by
    have h := ((measurable_pi_apply (Fin.last k)).comp hT).comp
      (measurable_id.prodMk (measurable_const : Measurable (fun _ : Row k => (0 : ℝ))))
    have he : (fun u : Row k => T (u,0) (Fin.last k)) = m := by
      funext u
      simp only [T,m,stepRow,Fin.snoc_last,mul_zero,add_zero]
    rw [← he]
    exact h
  have hPick : Measurable (pick (classPos P p (k+1) c)) :=
    measurable_pi_iff.2 fun _ => measurable_pi_apply _
  unfold classPosLaw
  rw [population_step_law,Measure.map_map hPick hT,
    Measure.map_map (classPositiveSplit hp hc).measurable (hPick.comp hT)]
  have he : classPositiveSplit hp hc ∘ pick (classPos P p (k+1) c) ∘ T =
      fun x : Row k × ℝ => (U x.1,m x.1 + s*x.2) := by
    funext x
    simp only [Function.comp_apply,classPositiveSplit_pick,T,stepRow,Fin.init_snoc,Fin.snoc_last,U,m,s,
        Program.pivot] <;> rfl
  rw [he]
  obtain ⟨h₁,h₂⟩ := gaussian_append_null_sets μ hU hm (Real.sqrt_pos.2 hp).ne'
  have hg₁ : gaussianReal 0 1 ≪ (volume : Measure ℝ) :=
    gaussianReal_absolutelyContinuous 0 one_ne_zero
  have hg₂ : (volume : Measure ℝ) ≪ gaussianReal 0 1 :=
    gaussianReal_absolutelyContinuous' 0 one_ne_zero
  exact ⟨h₁.trans (Measure.AbsolutelyContinuous.rfl.prod hg₂),
    (Measure.AbsolutelyContinuous.rfl.prod hg₁).trans h₂⟩

end TensorEngine.BorelFeedback.VarDim
