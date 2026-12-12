import TensorEngine.Proofs.VardimRate.BetaStar.InnovationSupport
import TensorEngine.Proofs.VardimRate.BetaStar.ResidualProgram
import TensorEngine.Proofs.VardimRate.BetaStar.SequentialLaw
import TensorEngine.Proofs.VardimRate.BetaStar.RowMask
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.VardimRate.BetaStar.TranscriptInnovation

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- One innovation column, retaining only its actual output block. -/
def innovationColumn (n : C → ℕ) (x : P.Sample n) (t : Fin P.T) :
    Fin (n (P.spec.outputClass t)) → ℝ :=
  fun i => (P.G n x t).ofLp ⟨_, i⟩

/-- Independent innovations have a product law before rearranging coordinates. -/
theorem innovation_columns (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) :
    (P.sampleLaw n).map (P.innovationColumn n) =
      Measure.pi (fun t : Fin P.T => Measure.pi fun _ : Fin (n (P.spec.outputClass t)) =>
        gaussianReal 0 1) := by
  have hobs := P.innovation_observed n p q hp
  have hind := P.innovation_law n p q hp hn
  let μ := P.sampleLaw n
  haveI : IsProbabilityMeasure μ := by unfold μ Program.sampleLaw; infer_instance
  let Y (t : Fin P.T) (x : P.Sample n) := P.innovationColumn n x t
  have hm (t : Fin P.T) : Measurable (Y t) := (hind t).1
  have hprefix (t : Fin P.T) : IndepFun (Y t)
      (fun x (j : Fin t.val) => Y (Fin.castLE t.isLt.le j) x) μ := by
    let r (j : Fin t.val) : Fin P.T := Fin.castLE t.isLt.le j
    choose f hf he using (fun j : Fin t.val => hobs (r j))
    let F (o : Fin t.val → Vec (Coord n) × Vec (Coord n)) (j : Fin t.val)
        (i : Fin (n (P.spec.outputClass (r j)))) : ℝ :=
      (f j (fun k : Fin ((r j).val+1) => o (Fin.castLE (Nat.succ_le_of_lt j.isLt) k))).ofLp
        ⟨P.spec.outputClass (r j),i⟩
    have hF : Measurable F := by
      refine Measurable.of_eval fun j => Measurable.of_eval fun i => ?_
      have hj : Measurable fun o : Fin t.val → Vec (Coord n) × Vec (Coord n) =>
          fun k : Fin ((r j).val+1) => o (Fin.castLE (Nat.succ_le_of_lt j.isLt) k) :=
        Measurable.of_eval fun k => measurable_pi_apply _
      have hmj := (hf j).comp hj
      exact ((measurable_pi_apply _).comp (WithLp.measurable_ofLp 2 _)).comp hmj
    let obs (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
    have hI : IndepFun (Y t) (F ∘ obs) μ :=
      (hind t).2.2.comp measurable_id hF
    have hEq : (fun x (j : Fin t.val) => Y (r j) x) = F ∘ obs := by
      funext x j i
      change (P.G n x (r j)).ofLp _ = (f j (fun k => obs x (Fin.castLE (Nat.succ_le_of_lt j.isLt) k))).ofLp _
      rw [he j x] <;> rfl
    change IndepFun (Y t) (fun x (j : Fin t.val) => Y (r j) x) μ
    rw [hEq]
    exact hI
  rw [map_pi_of_fresh_prefix μ Y hm hprefix]
  have hEq : (fun t => μ.map (Y t)) = (fun t : Fin P.T =>
      Measure.pi fun _ : Fin (n (P.spec.outputClass t)) => gaussianReal 0 1) :=
    funext fun t => (hind t).2.1
  rw [hEq]

/-- Rearrange rectangular innovation columns into class rows. -/
def columnsToRows (n : C → ℕ) (c : C)
    (v : ∀ t : Fin P.T, Fin (n (P.spec.outputClass t)) → ℝ) (i : Fin (n c))
    (t : Fin P.T) : ℝ :=
  if h : c = P.spec.outputClass t then v t (h ▸ i) else 0

/-- Zero padding does not change the actual innovation coordinates. -/
theorem gaussian_rows_eq (n : C → ℕ) (c : C) (x : P.Sample n) :
    P.gaussianRow n x c = P.columnsToRows n c (P.innovationColumn n x) := by
  funext i t
  by_cases h : c = P.spec.outputClass t
  · subst c
    simp only [gaussianRow,columnsToRows,dite_eq_left rfl,innovationColumn]
  · simp only [gaussianRow,columnsToRows,dite_eq_right h]
    exact P.innovation_supported n x t ⟨c,i⟩ h

/-- The coordinate rearrangement preserves the standard Gaussian product law. -/
theorem column_row_map (n : C → ℕ) (c : C) :
    (Measure.pi (fun t : Fin P.T => Measure.pi fun _ : Fin (n (P.spec.outputClass t)) =>
      gaussianReal 0 1)).map (P.columnsToRows n c) =
        (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T).map
          (fun z i => P.mask c (z i)) := by
  let γ := gaussianReal 0 1
  let μ (t : Fin P.T) : Measure ℝ := if P.spec.outputClass t = c then γ else Measure.dirac 0
  let f (t : Fin P.T) (v : Fin (n (P.spec.outputClass t)) → ℝ) (i : Fin (n c)) : ℝ :=
    if h : c = P.spec.outputClass t then v (h ▸ i) else 0
  have hμ (t) : IsProbabilityMeasure (μ t) := by dsimp [μ]; split <;> infer_instance
  letI : ∀ t, IsProbabilityMeasure (μ t) := hμ
  have hf (t) : Measurable (f t) := by
    apply Measurable.of_eval
    intro i
    by_cases ht : c = P.spec.outputClass t
    · let j : Fin (n (P.spec.outputClass t)) := ht ▸ i
      have hj : Measurable (fun v : Fin (n (P.spec.outputClass t)) → ℝ => v j) :=
        measurable_pi_apply j
      simpa only [f, dite_eq_left ht, j] using hj
    · simp [f, ht]
  have hDirac : Measure.pi (fun _ : Fin (n c) => Measure.dirac (0:ℝ)) =
      Measure.dirac (0 : Fin (n c) → ℝ) := by
    have he : MeasurePreserving (fun _ : Fin (n c) → ℝ => (0 : Fin (n c) → ℝ))
        (Measure.pi fun _ : Fin (n c) => γ)
        (Measure.pi fun _ : Fin (n c) => Measure.dirac (0:ℝ)) :=
      measurePreserving_pi _ _ (fun _ =>
        ⟨measurable_const, by rw [Measure.map_const,measure_univ,one_smul,Pi.zero_apply]⟩)
    simpa only [Measure.map_const,measure_univ,one_smul] using he.map_eq.symm
  have hcol (t : Fin P.T) :
      (Measure.pi fun _ : Fin (n (P.spec.outputClass t)) => γ).map (f t) =
        Measure.pi fun _ : Fin (n c) => μ t := by
    by_cases ht : c = P.spec.outputClass t
    · subst c
      simp [f, μ]
    · change _ = Measure.pi (fun _ : Fin (n c) => μ t)
      have hf0 : f t = fun _ => (0 : Fin (n c) → ℝ) := by
        funext v i
        exact dif_neg ht
      rw [hf0,Measure.map_const,measure_univ,one_smul]
      simp only [μ,if_neg (Ne.symm ht),hDirac]
  have hcol' :
      (Measure.pi fun t : Fin P.T => Measure.pi fun _ : Fin (n (P.spec.outputClass t)) => γ).map
        (fun v t => f t (v t)) =
      Measure.pi fun t : Fin P.T => Measure.pi fun _ : Fin (n c) => μ t :=
    (measurePreserving_pi _ _ (fun t => ⟨hf t, hcol t⟩)).map_eq
  have hswap : MeasurePreserving (fun v : Fin P.T → Fin (n c) → ℝ => fun i t => v t i)
      (Measure.pi fun t : Fin P.T => Measure.pi fun _ : Fin (n c) => μ t)
      (Measure.pi fun _ : Fin (n c) => Measure.pi μ) := by
    have hc : MeasurePreserving (MeasurableEquiv.curry (Fin P.T) (Fin (n c)) ℝ)
        (Measure.pi fun x : Fin P.T × Fin (n c) => μ x.1)
        (Measure.pi fun t : Fin P.T => Measure.pi fun _ : Fin (n c) => μ t) := by
      refine ⟨(MeasurableEquiv.curry _ _ _).measurable, ?_⟩
      simpa only [Measure.infinitePi_eq_pi] using
        Measure.infinitePi_map_curry (fun (t : Fin P.T) (_ : Fin (n c)) => μ t)
    have hc' : MeasurePreserving (MeasurableEquiv.curry (Fin (n c)) (Fin P.T) ℝ)
        (Measure.pi fun x : Fin (n c) × Fin P.T => μ x.2)
        (Measure.pi fun _ : Fin (n c) => Measure.pi μ) := by
      refine ⟨(MeasurableEquiv.curry _ _ _).measurable, ?_⟩
      simpa only [Measure.infinitePi_eq_pi] using
        Measure.infinitePi_map_curry (fun (_ : Fin (n c)) (t : Fin P.T) => μ t)
    exact hc'.comp ((measurePreserving_piCongrLeft
      (fun x : Fin (n c) × Fin P.T => μ x.2) (Equiv.prodComm _ _)).comp hc.symm)
  have hmask (t : Fin P.T) :
      γ.map (fun z : ℝ => if P.spec.outputClass t = c then z else 0) = μ t := by
    by_cases ht : P.spec.outputClass t = c
    · simp [μ, ht]
    · simp [μ, ht]
  have hm : MeasurePreserving (P.mask c) (Programs.stdPi P.T) (Measure.pi μ) :=
    measurePreserving_pi _ _ (fun t => ⟨by split <;> fun_prop, hmask t⟩)
  have hrow := (measurePreserving_pi _ _ (fun _ : Fin (n c) => hm)).map_eq
  rw [hrow]
  change (Measure.pi fun t : Fin P.T => Measure.pi fun _ : Fin (n (P.spec.outputClass t)) => γ).map
    ((fun v : Fin P.T → Fin (n c) → ℝ => fun i t => v t i) ∘ (fun v t => f t (v t))) = _
  have hmf : Measurable
      (fun v : ∀ t : Fin P.T, Fin (n (P.spec.outputClass t)) → ℝ => fun t => f t (v t)) := by
    apply Measurable.of_eval
    intro t
    exact (hf t).comp (show Measurable
      (fun v : ∀ s : Fin P.T, Fin (n (P.spec.outputClass s)) → ℝ => v t) from measurable_pi_apply t)
  rw [← Measure.map_map hswap.measurable hmf, hcol', hswap.map_eq]

/-- The innovation columns and the coordinate rearrangement are measurable. -/
theorem gaussian_coordinates_measurable (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q)
    (hn : ∀ c, 0 < n c) (c : C) :
    Measurable (P.innovationColumn n) ∧ Measurable (P.columnsToRows n c) := by
  have h := P.innovation_law n p q hp hn
  refine ⟨Measurable.of_eval (fun t => (h t).1), ?_⟩
  refine Measurable.of_eval fun i => Measurable.of_eval fun t => ?_
  by_cases ht : c = P.spec.outputClass t
  · have hcol : Measurable
        (fun v : ∀ s : Fin P.T, Fin (n (P.spec.outputClass s)) → ℝ => v t) :=
      measurable_pi_apply t
    simp only [columnsToRows, dif_pos ht]
    exact (measurable_pi_apply (ht ▸ i)).comp hcol
  · simp [columnsToRows, ht]

/-- Exact i.i.d. Gaussian law of the rows in each width class. -/
theorem gaussian_rows_law (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c)
 (c : C) :
    (P.sampleLaw n).map (fun x => P.gaussianRow n x c) =
      (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T).map
        (fun z i => P.mask c (z i)) := by
  have hm := P.gaussian_coordinates_measurable n p q hp hn c
  simp_rw [P.gaussian_rows_eq n c]
  change (P.sampleLaw n).map (P.columnsToRows n c ∘ P.innovationColumn n) = _
  rw [← Measure.map_map hm.2 hm.1, P.innovation_columns n p q hp hn]
  exact P.column_row_map n c

/-- Any measurable row event transports to the abstract i.i.d. Gaussian law. -/
theorem gaussian_row_event (n : C → ℕ) (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c)
    (c : C) (S : Set (Fin (n c) → Fin P.T → ℝ)) (hS : MeasurableSet S) :
    P.sampleLaw n ((fun x => P.gaussianRow n x c) ⁻¹' S) =
      (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T)
        ((fun z i => P.mask c (z i)) ⁻¹' S) := by
  have hm := P.gaussian_coordinates_measurable n p q hp hn c
  have hactual : Measurable fun x => P.gaussianRow n x c := by
    have h := hm.2.comp hm.1
    simpa only [Function.comp_def, ← P.gaussian_rows_eq n c] using h
  have hrows : Measurable fun z : Fin (n c) → Fin P.T → ℝ => fun i => P.mask c (z i) :=
    Measurable.of_eval fun i => (P.mask_measurable c).comp (measurable_pi_apply i)
  rw [← Measure.map_apply hactual hS, ← Measure.map_apply hrows hS,
    P.gaussian_rows_law n p q hp hn c]

end TensorEngine.VardimReal.BetaStar.Program
