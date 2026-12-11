-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Rows

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [DecidableEq C] (P : Program C)

/-- Each symbolic output or input depends only on Gaussian coordinates in its own class. -/
theorem row_class_local (θ : P.Params) (z z' : Fin P.T → ℝ) (t : Fin P.T) :
    ((∀ i : Fin P.T, P.spec.outputClass i = P.spec.outputClass t → z i = z' i) →
      P.rowG θ z t = P.rowG θ z' t) ∧
    ((∀ i : Fin P.T, P.spec.outputClass i = P.spec.inputClass t → z i = z' i) →
      P.rowH θ z t = P.rowH θ z' t) := by
  suffices h : ∀ k, ∀ t : Fin P.T, t.val = k →
      ((∀ i : Fin P.T, P.spec.outputClass i = P.spec.outputClass t → z i = z' i) →
        P.rowG θ z t = P.rowG θ z' t) ∧
      ((∀ i : Fin P.T, P.spec.outputClass i = P.spec.inputClass t → z i = z' i) →
        P.rowH θ z t = P.rowH θ z' t) from h t t rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro t ht
    subst k
    constructor
    · intro h
      have hhat : P.hats θ z t = P.hats θ z' t := by
        unfold hats
        refine sum_congr rfl fun s hs => ?_
        have he : P.spec.outputClass s = P.spec.outputClass t := by
          rcases mem_insert.mp hs with rfl | hs
          · rfl
          · obtain ⟨hm, htr⟩ := ((mem_filter.mp hs).2).2
            simp only [Spec.outputClass, hm, htr]
        rw [h s he]
      rw [P.rowG_eq, P.rowG_eq, hhat]
      congr 1
      refine sum_congr rfl fun r hr => ?_
      obtain ⟨hlt, hm, htr⟩ := (mem_filter.mp hr).2
      have he : P.spec.inputClass r = P.spec.outputClass t := by
        unfold Spec.inputClass Spec.outputClass
        rw [hm]
        cases he₁ : P.spec.tr r <;> cases he₂ : P.spec.tr t <;>
          simp_all
      rw [(ih r hlt r rfl).2 (fun i hi => h i (hi.trans he))]
    · intro h
      unfold rowH rowInput
      apply congrArg (fun v => P.spec.σ t * P.spec.φ t (P.momPrefix θ t) v)
      funext i
      by_cases hi : P.spec.outputClass i = P.spec.inputClass t
      · simp only [ite_eq_left hi]
        exact (ih i i.isLt (Fin.castLE t.isLt.le i) rfl).1
          (fun j hj => h j (hj.trans hi))
      · simp [hi]

/-- Symbolic G- and H-rows are measurable in their Gaussian coordinates. -/
theorem row_measurable (p q : ℕ) (hp : P.Valid p q) (θ : P.Params) (t : Fin P.T) :
    Measurable (fun z => P.rowG θ z t) ∧ Measurable (fun z => P.rowH θ z t) := by
  obtain ⟨L,hL⟩ := hp.regularity
  suffices h : ∀ k, ∀ t : Fin P.T, t.val = k →
    Measurable (fun z => P.rowG θ z t) ∧ Measurable (fun z => P.rowH θ z t) from h t t rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro t ht
    subst k
    constructor
    · have hhat : Measurable (fun z => P.hats θ z t) := by
        unfold hats
        exact measurable_sum _ (fun s _ => (measurable_pi_apply s).const_mul _)
      simp_rw [P.rowG_eq]
      exact hhat.add (measurable_sum _ fun s hs =>
        ((ih s (((mem_filter.mp hs).2).1) s rfl).2).const_mul _)
    · let v (z : Fin P.T → ℝ) (s : Fin t.val) :=
        if P.spec.outputClass s = P.spec.inputClass t then
          P.rowG θ z (Fin.castLE t.isLt.le s) else 0
      have hv : Measurable v := by
        refine Measurable.of_eval fun i => ?_
        by_cases h : P.spec.outputClass i = P.spec.inputClass t
        · simpa only [v,ite_eq_left h] using (ih i i.isLt (Fin.castLE t.isLt.le i) rfl).1
        · simp [v,h]
      have hm : Measurable fun z => Fin.append (P.momPrefix θ t) (v z) := by
        apply Measurable.of_eval
        intro i
        refine Fin.addCases ?_ ?_ i
        · intro s
          simpa only [Fin.append_left] using (measurable_const : Measurable
            fun _ : Fin P.T → ℝ => P.momPrefix θ t s)
        · intro s
          simpa only [Fin.append_right, Function.comp_def] using (measurable_pi_apply s).comp hv
      have hφ := (hL.input_pl t t.isLt).continuous.measurable.comp hm
      simpa only [Function.comp_def, Fin.append_left, Fin.append_right, rowH, rowInput, v] using hφ

/-- Keep causal parameter rows before the cutoff and set all unused suffix values to zero. -/
def Params.trim {P : Program C} (θ : P.Params) (cutoff : ℕ) : P.Params :=
  ⟨fun t r => if t.val < cutoff then θ.a t r else 0,
   fun t r => if t.val < cutoff then θ.gamma t r else 0,
   fun t => if t.val < cutoff then θ.mu t else 0⟩

/-- Trimming a parameter suffix does not affect H-rows at the cutoff or earlier G-rows. -/
theorem row_trim (θ : P.Params) (cutoff : ℕ) (z : Fin P.T → ℝ) (t : Fin P.T) :
    (t.val < cutoff → P.rowG (θ.trim cutoff) z t = P.rowG θ z t) ∧
    (t.val ≤ cutoff → P.rowH (θ.trim cutoff) z t = P.rowH θ z t) := by
  suffices h : ∀ k, ∀ t : Fin P.T, t.val = k →
      (t.val < cutoff → P.rowG (θ.trim cutoff) z t = P.rowG θ z t) ∧
      (t.val ≤ cutoff → P.rowH (θ.trim cutoff) z t = P.rowH θ z t)
    from h t t rfl
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro t ht
    subst k
    constructor
    · intro hl
      rw [P.rowG_eq, P.rowG_eq]
      have hhat : P.hats (θ.trim cutoff) z t = P.hats θ z t := by
        simp only [hats, Params.trim, ite_eq_left hl]
      rw [hhat]
      congr 1
      refine sum_congr rfl fun s hs => ?_
      have hst : s < t := ((mem_filter.mp hs).2).1
      rw [(ih s hst s rfl).2 ((show s.val < t.val from hst).le.trans hl.le)]
      simp only [Params.trim, ite_eq_left hl]
    · intro hl
      have hμ : P.momPrefix (θ.trim cutoff) t = P.momPrefix θ t := by
        funext b
        simp only [momPrefix, dite_eq_left (b.isLt.trans t.isLt), Params.trim,
          ite_eq_left (b.isLt.trans_le hl)]
      unfold rowH rowInput
      rw [hμ]
      apply congrArg (fun v => P.spec.σ t*P.spec.φ t (P.momPrefix θ t) v)
      funext s
      by_cases hc : P.spec.outputClass s = P.spec.inputClass t
      · simp only [ite_eq_left hc]
        exact (ih s s.isLt _ rfl).1 (s.isLt.trans_le hl)
      · simp [hc]

/-- The moment at a slot only uses parameters of strictly earlier slots. -/
theorem rowMoment_trim (θ : P.Params) (cutoff : ℕ) (z : Fin P.T → ℝ) (t : Fin P.T)
    (ht : t.val ≤ cutoff) : P.rowMoment (θ.trim cutoff) z t = P.rowMoment θ z t := by
  have hμ : P.momPrefix (θ.trim cutoff) t = P.momPrefix θ t := by
    funext b
    simp only [momPrefix, dite_eq_left (b.isLt.trans t.isLt), Params.trim,
      ite_eq_left (b.isLt.trans_le ht)]
  unfold rowMoment
  rw [hμ]
  apply congrArg (P.spec.ψ t (P.momPrefix θ t))
  funext s
  by_cases hs : P.spec.outputClass s = P.spec.momentClass t
  · simp only [ite_eq_left hs]
    exact (P.row_trim θ cutoff z _).1 (s.isLt.trans_le ht)
  · simp [hs]

end TensorEngine.VardimReal.BetaStar.Program
