import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments
import TensorEngine.Proofs.BorelFeedback.VarDim.RatioNull
import TensorEngine.Proofs.BorelFeedback.ReducedAppendLaw
import TensorEngine.Proofs.Programs.Measurable.CondFluct

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {p : Scales} {c : C}

private def classCastSucc (i : ↑(classPos P p k c)) : ↑(classPos P p (k+1) c) :=
  ⟨i.val.castSucc, by simpa [classPos,Program.pos] using i.property⟩

private def classLast (hp : 0 < P.pivot p k) (hc : P.outputClass k = c) :
    ↑(classPos P p (k+1) c) :=
  ⟨Fin.last k,by simp [classPos,Program.pos,hp,hc]⟩

private def classEarlier (i : ↑(classPos P p (k+1) c)) (hi : i.val.val < k) :
    ↑(classPos P p k c) :=
  ⟨⟨i.val.val,hi⟩, by simpa [classPos,Program.pos] using i.property⟩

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
    simp only [Function.comp_apply,classPositiveSplit_pick,T,stepRow,Fin.init_snoc,Fin.snoc_last,U,m,s,Program.pivot] <;> rfl
  rw [he]
  obtain ⟨h₁,h₂⟩ := gaussian_append_null_sets μ hU hm (Real.sqrt_pos.2 hp).ne'
  have hg₁ : gaussianReal 0 1 ≪ (volume : Measure ℝ) :=
    gaussianReal_absolutelyContinuous 0 one_ne_zero
  have hg₂ : (volume : Measure ℝ) ≪ gaussianReal 0 1 :=
    gaussianReal_absolutelyContinuous' 0 one_ne_zero
  exact ⟨h₁.trans (Measure.AbsolutelyContinuous.rfl.prod hg₂),
    (Measure.AbsolutelyContinuous.rfl.prod hg₁).trans h₂⟩

/-- The Gaussian append lemma may track just the retained coordinates of the requested class,
    and only those rows which are actually in its active window. -/
lemma resGen_projected_ac_succ {α ι : Type*} [MeasurableSpace α] {n : ℕ}
    {mat : ℕ → Fin M} {tr : ℕ → Bool} {X : GenX.InMap} {SX SU : Finset ℕ}
    (hX : GenX.Meas X) {ν : Measure α} {S : Set (Fin n → Row k)} (hS : MeasurableSet S)
    (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ j ∈ SU, j < k ∧ cls mat tr j = oppClass mat tr k)
    (hgood : ∀ E ∈ S, GoodPrefix mat tr X SX SU E)
    {U : Row k → α} (hU : Measurable U) (idx : ι → Fin n)
    (hAC : RestrictedAC (Limits.weightLaw n k) ν S (fun i E => U (GenX.resGen mat tr X k E (idx i))))
    {B : Set (α × ℝ)} (hB : MeasurableSet B) (hnull : (ν.prod (gaussianReal 0 1)) B = 0) (i : ι) :
    Limits.weightLaw n (k+1) (initCol ⁻¹' S ∩ {E |
      let u := GenX.resGen mat tr X (k+1) E (idx i)
      (U (Fin.init u),u (Fin.last k)) ∈ B}) = 0 := by
  let P₀ := (Limits.weightLaw n k).prod (stdPi n)
  let u (i : ι) (E : Fin n → Row k) := U (GenX.resGen mat tr X k E (idx i))
  have hu (i : ι) : Measurable (u i) := hU.comp
    ((measurable_pi_apply (idx i)).comp (GenX.measurable_resGen mat tr X hX k))
  have hR := (measurable_pi_apply (idx i)).comp (GenX.measurable_resGen mat tr X hX (k+1))
  have hInit : Measurable (Fin.init : Row (k+1) → Row k) :=
    measurable_pi_iff.2 fun j => measurable_pi_apply j.castSucc
  have hset : MeasurableSet (initCol ⁻¹' S ∩ {E |
      let u := GenX.resGen mat tr X (k+1) E (idx i)
      (U (Fin.init u),u (Fin.last k)) ∈ B}) :=
    (hS.preimage (measurable_initCol n k)).inter
      (hB.preimage ((hU.comp (hInit.comp hR)).prodMk ((measurable_pi_apply _).comp hR)))
  rw [weightLaw_eq_snocCol,Measure.map_apply (measurable_snocCol n k) hset]
  have hacP : RestrictedAC P₀ ν (Prod.fst ⁻¹' S)
      (fun i (x : (Fin n → Row k) × Row n) => u i x.1) := by
    intro A hA hn j
    have h : Prod.fst ⁻¹' S ∩ (fun p : (Fin n → Row k) × Row n => u j p.1) ⁻¹' A =
        (S ∩ u j ⁻¹' A) ×ˢ Set.univ := by ext p; simp
    rw [h,Measure.prod_prod,hAC A hA hn j,zero_mul]
  have hWeight (j : ι) := measurable_condWeight (mat := mat) (tr := tr) (k := k) SU hX hS (idx j)
  have hStd (j : ι) := indep_unit_functional (Limits.weightLaw n k) (hWeight j) (sum_condWeight_sq hgood (idx j))
  have hStep := restricted_ac_step (P := P₀) measurable_fst hS hu hacP
    (a := fun j f => condMean mat tr X SX SU f (idx j))
    (σ := fun j f => condScale mat tr X SU f (idx j)) (fun j => measurable_condMean SX SU hX (idx j))
    (fun j => measurable_condScale SU hX (idx j))
    (fun j f hf => mul_ne_zero (hgood f hf).2.2.2.2.1
      (Real.sqrt_pos.2 (sub_pos.2 ((hgood f hf).2.2.2.2.2 (idx j)))).ne')
    (fun j => measurable_unitFun (hWeight j)) (fun j => (hStd j).1) (fun j => (hStd j).2)
    (measurable_const : Measurable (fun _ : α => (0 : ℝ))) (q := 1) one_ne_zero hB (by
      rwa [← Measure.prod_apply hB]) i
  refine measure_mono_null (fun x hx => ?_) hStep
  obtain ⟨hx₁,hx₂⟩ := hx
  have hxS : x.1 ∈ S := by
    rw [← initCol_snocCol x.1 x.2]
    exact hx₁
  refine ⟨hxS,?_⟩
  change (u i x.1,condMean mat tr X SX SU x.1 (idx i) +
    condScale mat tr X SU x.1 (idx i) * unitFun (condWeight mat tr X SU S (idx i)) x) ∈ B
  rw [← resGen_snocCol_good hSX hSU hxS (hgood _ hxS) (idx i)]
  have hOld := resGen_init (mat := mat) (tr := tr) (X := X) (snocCol x) (idx i)
  rw [initCol_snocCol] at hOld
  have hNew : GenX.colOf (GenX.resGen mat tr X (k+1) (snocCol x)) k (idx i) =
      GenX.resGen mat tr X (k+1) (snocCol x) (idx i) (Fin.last k) := by
    simp only [GenX.colOf,dite_eq_left (Nat.lt_succ_self k)]
    rfl
  rw [hNew]
  change (U (Fin.init (GenX.resGen mat tr X (k+1) (snocCol x) (idx i))),
    GenX.resGen mat tr X (k+1) (snocCol x) (idx i) (Fin.last k)) ∈ B at hx₂
  rw [hOld] at hx₂
  exact hx₂

end TensorEngine.BorelFeedback.VarDim
