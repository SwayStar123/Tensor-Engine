/- Efron-Stein inequality for product probability measures: `Var F ≤ Σ_i E[Var_i F]`.
   Proved by induction on the number of coordinates from the two-factor inequality
   `Var G ≤ E_y Var_x G + E_x Var_y G`, which follows from Bessel's inequality in `L²`. -/
import Mathlib.MeasureTheory.Function.L2Space
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Probability.Moments.Variance
import Mathlib.MeasureTheory.Constructions.Pi
import TensorEngine.Proofs.Programs.Defs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Poincare

open Programs (stdPi)

section L2

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g : Ω → ℝ}

/-- The variance as an explicit integral: `E (f - E f)² = E f² - (E f)²`. -/
lemma integral_centered_sq [IsProbabilityMeasure μ] (hf : MemLp f 2 μ) :
    ∫ x, (f x - ∫ y, f y ∂μ) ^ 2 ∂μ = ∫ x, f x ^ 2 ∂μ - (∫ x, f x ∂μ) ^ 2 := by
  simpa using (variance_eq_integral hf.aemeasurable).symm.trans (variance_eq_sub hf)

/-- Jensen for the square: `(E f)² ≤ E f²`. -/
lemma sq_integral_le [IsProbabilityMeasure μ] (hf : MemLp f 2 μ) :
    (∫ x, f x ∂μ) ^ 2 ≤ ∫ x, f x ^ 2 ∂μ := by
  have h := variance_eq_sub hf
  simp only [Pi.pow_apply] at h
  linarith [variance_nonneg f μ]

lemma integral_add_sq (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ x, (f x + g x) ^ 2 ∂μ
      = ∫ x, f x ^ 2 ∂μ + 2 * ∫ x, f x * g x ∂μ + ∫ x, g x ^ 2 ∂μ := by
  have hfg : Integrable (fun x => f x * g x) μ := hf.integrable_mul hg
  have h : ∀ x, (f x + g x) ^ 2 = f x ^ 2 + 2 * (f x * g x) + g x ^ 2 := fun x => by ring
  simp only [h]
  have i3 : Integrable (fun x => f x ^ 2 + 2 * (f x * g x)) μ :=
    hf.integrable_sq.add (hfg.const_mul 2)
  rw [integral_add i3 hg.integrable_sq, integral_add hf.integrable_sq (hfg.const_mul 2),
    integral_const_mul]

lemma integral_sub_sq (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ x, (f x - g x) ^ 2 ∂μ
      = ∫ x, f x ^ 2 ∂μ - 2 * ∫ x, f x * g x ∂μ + ∫ x, g x ^ 2 ∂μ := by
  have := integral_add_sq hf hg.neg
  simpa [sub_eq_add_neg, integral_neg, mul_neg] using this

/-- Bessel's inequality for two `L²` functions `A`, `B` with `⟨U, A⟩ = ‖A‖²`, `⟨U, B⟩ = ‖B‖²`,
`⟨A, B⟩ = 0`. -/
lemma bessel {U A B : Ω → ℝ} (hU : MemLp U 2 μ) (hA : MemLp A 2 μ) (hB : MemLp B 2 μ)
    (hUA : ∫ x, U x * A x ∂μ = ∫ x, A x ^ 2 ∂μ) (hUB : ∫ x, U x * B x ∂μ = ∫ x, B x ^ 2 ∂μ)
    (hAB : ∫ x, A x * B x ∂μ = 0) :
    ∫ x, A x ^ 2 ∂μ + ∫ x, B x ^ 2 ∂μ ≤ ∫ x, U x ^ 2 ∂μ := by
  have h0 : 0 ≤ ∫ x, (U x - (A x + B x)) ^ 2 ∂μ := integral_nonneg fun x => sq_nonneg _
  have hAB' : MemLp (fun x => A x + B x) 2 μ := hA.add hB
  have e1 := integral_sub_sq hU hAB'
  beta_reduce at e1
  rw [e1, integral_add_sq hA hB] at h0
  have h1 : ∫ x, U x * (A x + B x) ∂μ = ∫ x, U x * A x ∂μ + ∫ x, U x * B x ∂μ := by
    simp only [mul_add]
    exact integral_add (hU.integrable_mul hA) (hU.integrable_mul hB)
  rw [h1, hUA, hUB, hAB] at h0
  linarith

end L2

section Product

variable {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] {μ : Measure α} {ν : Measure β}
  [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] {G : α × β → ℝ}

lemma ae_slice_memLp (hG : MemLp G 2 (μ.prod ν)) : ∀ᵐ x ∂μ, MemLp (fun y => G (x, y)) 2 ν := by
  filter_upwards [hG.integrable_sq.prod_right_ae, hG.aestronglyMeasurable.prodMk_left]
    with x h1 h2
  exact (memLp_two_iff_integrable_sq h2).2 h1

lemma ae_slice_memLp_snd (hG : MemLp G 2 (μ.prod ν)) : ∀ᵐ y ∂ν, MemLp (fun x => G (x, y)) 2 μ := by
  simpa using ae_slice_memLp (hG.comp_measurePreserving Measure.measurePreserving_swap)

lemma memLp_rowMean (hG : MemLp G 2 (μ.prod ν)) : MemLp (fun x => ∫ y, G (x, y) ∂ν) 2 μ := by
  have hm : AEStronglyMeasurable (fun x => ∫ y, G (x, y) ∂ν) μ :=
    hG.aestronglyMeasurable.integral_prod_right'
  refine (memLp_two_iff_integrable_sq hm).2 ?_
  refine hG.integrable_sq.integral_prod_left.mono' (hm.pow 2) ?_
  filter_upwards [ae_slice_memLp hG] with x hx
  rw [Real.norm_of_nonneg (sq_nonneg _)]
  exact sq_integral_le hx

/-- The mean over `x` of the variance in `y`, and its integrability. -/
lemma integral_slice_var (hG : MemLp G 2 (μ.prod ν)) :
    Integrable (fun x => Var[fun y => G (x, y); ν]) μ ∧
      ∫ x, Var[fun y => G (x, y); ν] ∂μ
        = ∫ p, G p ^ 2 ∂μ.prod ν - ∫ x, (∫ y, G (x, y) ∂ν) ^ 2 ∂μ := by
  have hS : Integrable (fun x => ∫ y, G (x, y) ^ 2 ∂ν) μ := hG.integrable_sq.integral_prod_left
  have hA : Integrable (fun x => (∫ y, G (x, y) ∂ν) ^ 2) μ := (memLp_rowMean hG).integrable_sq
  have hae : (fun x => Var[fun y => G (x, y); ν])
      =ᵐ[μ] fun x => ∫ y, G (x, y) ^ 2 ∂ν - (∫ y, G (x, y) ∂ν) ^ 2 := by
    filter_upwards [ae_slice_memLp hG] with x hx
    simpa using variance_eq_sub hx
  refine ⟨(hS.sub hA).congr hae.symm, ?_⟩
  rw [integral_congr_ae hae, integral_sub hS hA, ← integral_prod (fun p => G p ^ 2)
    hG.integrable_sq]

lemma inner_row (hG : MemLp G 2 (μ.prod ν)) :
    ∫ p, (G p - ∫ q, G q ∂μ.prod ν) * ((∫ y, G (p.1, y) ∂ν) - ∫ q, G q ∂μ.prod ν) ∂μ.prod ν
      = ∫ x, ((∫ y, G (x, y) ∂ν) - ∫ q, G q ∂μ.prod ν) ^ 2 ∂μ := by
  set m := ∫ q, G q ∂μ.prod ν
  have hA : MemLp (fun x => (∫ y, G (x, y) ∂ν) - m) 2 μ := (memLp_rowMean hG).sub (memLp_const m)
  have hAP : MemLp (fun p : α × β => (∫ y, G (p.1, y) ∂ν) - m) 2 (μ.prod ν) :=
    hA.comp_measurePreserving measurePreserving_fst
  have hI : Integrable (fun p => (G p - m) * ((∫ y, G (p.1, y) ∂ν) - m)) (μ.prod ν) :=
    (hG.sub (memLp_const m)).integrable_mul hAP
  rw [integral_prod _ hI]
  refine integral_congr_ae ?_
  filter_upwards [ae_slice_memLp hG] with x hx
  rw [integral_mul_const, integral_sub (hx.integrable one_le_two) (integrable_const m)]
  simp [sq]

lemma inner_col (hG : MemLp G 2 (μ.prod ν)) :
    ∫ p, (G p - ∫ q, G q ∂μ.prod ν) * ((∫ x, G (x, p.2) ∂μ) - ∫ q, G q ∂μ.prod ν) ∂μ.prod ν
      = ∫ y, ((∫ x, G (x, y) ∂μ) - ∫ q, G q ∂μ.prod ν) ^ 2 ∂ν := by
  have hG' : MemLp (fun q : β × α => G q.swap) 2 (ν.prod μ) :=
    hG.comp_measurePreserving Measure.measurePreserving_swap
  have h := inner_row hG'
  have hm : ∫ q, G q.swap ∂ν.prod μ = ∫ q, G q ∂μ.prod ν := integral_prod_swap G
  simp only [Prod.swap_prod_mk, hm] at h
  rw [← integral_prod_swap]
  simpa using h

lemma integrable_col_var (hG : MemLp G 2 (μ.prod ν)) :
    Integrable (fun y => Var[fun x => G (x, y); μ]) ν := by
  simpa using (integral_slice_var
    (hG.comp_measurePreserving Measure.measurePreserving_swap)).1

theorem es_prod (hG : MemLp G 2 (μ.prod ν)) :
    Var[G; μ.prod ν] ≤ ∫ x, Var[fun y => G (x, y); ν] ∂μ + ∫ y, Var[fun x => G (x, y); μ] ∂ν := by
  have hG' : MemLp (fun q : β × α => G q.swap) 2 (ν.prod μ) :=
    hG.comp_measurePreserving Measure.measurePreserving_swap
  have hl := (integral_slice_var hG).2
  have hr := (integral_slice_var hG').2
  simp only [Prod.swap_prod_mk] at hr
  rw [integral_prod_swap (fun p => G p ^ 2)] at hr
  set m := ∫ q, G q ∂μ.prod ν with hm
  have hma : ∫ x, (∫ y, G (x, y) ∂ν) ∂μ = m := (integral_prod G (hG.integrable one_le_two)).symm
  have hmb : ∫ y, (∫ x, G (x, y) ∂μ) ∂ν = m := by
    rw [hm, ← integral_prod_swap G]
    exact (integral_prod (fun q : β × α => G q.swap) (hG'.integrable one_le_two)).symm
  have hb : MemLp (fun y => ∫ x, G (x, y) ∂μ) 2 ν := by simpa using memLp_rowMean hG'
  have hA : MemLp (fun x => (∫ y, G (x, y) ∂ν) - m) 2 μ := (memLp_rowMean hG).sub (memLp_const m)
  have hB : MemLp (fun y => (∫ x, G (x, y) ∂μ) - m) 2 ν := hb.sub (memLp_const m)
  have hAP : MemLp (fun p : α × β => (∫ y, G (p.1, y) ∂ν) - m) 2 (μ.prod ν) :=
    hA.comp_measurePreserving measurePreserving_fst
  have hBP : MemLp (fun p : α × β => (∫ x, G (x, p.2) ∂μ) - m) 2 (μ.prod ν) :=
    hB.comp_measurePreserving measurePreserving_snd
  have hAB : ∫ p, ((∫ y, G (p.1, y) ∂ν) - m) * ((∫ x, G (x, p.2) ∂μ) - m) ∂μ.prod ν = 0 := by
    rw [integral_prod_mul (fun x => (∫ y, G (x, y) ∂ν) - m) (fun y => (∫ x, G (x, y) ∂μ) - m),
      integral_sub ((memLp_rowMean hG).integrable one_le_two) (integrable_const m), hma]
    simp
  have hfst : ∫ p, ((∫ y, G (p.1, y) ∂ν) - m) ^ 2 ∂μ.prod ν
      = ∫ x, ((∫ y, G (x, y) ∂ν) - m) ^ 2 ∂μ := by
    simpa using integral_fun_fst (μ := μ) (ν := ν) fun x => ((∫ y, G (x, y) ∂ν) - m) ^ 2
  have hsnd : ∫ p, ((∫ x, G (x, p.2) ∂μ) - m) ^ 2 ∂μ.prod ν
      = ∫ y, ((∫ x, G (x, y) ∂μ) - m) ^ 2 ∂ν := by
    simpa using integral_fun_snd (μ := μ) (ν := ν) fun y => ((∫ x, G (x, y) ∂μ) - m) ^ 2
  have hA2 : ∫ p, ((∫ y, G (p.1, y) ∂ν) - m) ^ 2 ∂μ.prod ν
      = ∫ x, (∫ y, G (x, y) ∂ν) ^ 2 ∂μ - m ^ 2 := by
    have := integral_centered_sq (memLp_rowMean hG)
    rw [hma] at this
    exact hfst.trans this
  have hB2 : ∫ p, ((∫ x, G (x, p.2) ∂μ) - m) ^ 2 ∂μ.prod ν
      = ∫ y, (∫ x, G (x, y) ∂μ) ^ 2 ∂ν - m ^ 2 := by
    have := integral_centered_sq hb
    rw [hmb] at this
    exact hsnd.trans this
  have hU : MemLp (fun p => G p - m) 2 (μ.prod ν) := hG.sub (memLp_const m)
  have hUA := inner_row hG
  have hUB := inner_col hG
  rw [← hm] at hUA hUB
  rw [← hfst] at hUA
  rw [← hsnd] at hUB
  have key := bessel hU hAP hBP hUA hUB hAB
  have hU2 : ∫ p, (G p - m) ^ 2 ∂μ.prod ν = ∫ p, G p ^ 2 ∂μ.prod ν - m ^ 2 := integral_centered_sq hG
  have hg : Var[G; μ.prod ν] = ∫ p, G p ^ 2 ∂μ.prod ν - m ^ 2 := by simpa using variance_eq_sub hG
  linarith

end Product

section Pi

variable {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ]

/-- The variance in coordinate `i` of `F`, the other coordinates frozen at `x`. -/
def sliceVar (μ : Measure α) {n : ℕ} (F : (Fin n → α) → ℝ) (i : Fin n) (x : Fin n → α) : ℝ :=
  Var[fun t => F (Function.update x i t); μ]

omit [IsProbabilityMeasure μ] in
lemma sliceVar_eq {n : ℕ} (F : (Fin (n + 1) → α) → ℝ) (i : Fin (n + 1)) (x : Fin (n + 1) → α) :
    sliceVar μ F i x = Var[fun t =>
      F ((MeasurableEquiv.piFinSuccAbove (fun _ => α) i).symm
        (t, (MeasurableEquiv.piFinSuccAbove (fun _ => α) i x).2)); μ] := by
  simp [sliceVar, Fin.insertNthEquiv]

/-- Slicing along coordinate `i`: integrability of `sliceVar` and its mean as a variance over the
remaining coordinates. -/
lemma integral_sliceVar {n : ℕ} {F : (Fin (n + 1) → α) → ℝ}
    (hF : MemLp F 2 (Measure.pi fun _ : Fin (n + 1) => μ)) (i : Fin (n + 1)) :
    Integrable (sliceVar μ F i) (Measure.pi fun _ : Fin (n + 1) => μ) ∧
      ∫ x, sliceVar μ F i x ∂Measure.pi (fun _ : Fin (n + 1) => μ)
        = ∫ y, Var[fun t => F ((MeasurableEquiv.piFinSuccAbove (fun _ => α) i).symm (t, y)); μ]
            ∂Measure.pi fun _ : Fin n => μ := by
  have hmp : MeasurePreserving (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => α) i)
      (Measure.pi fun _ : Fin (n + 1) => μ) (μ.prod (Measure.pi fun _ : Fin n => μ)) :=
    measurePreserving_piFinSuccAbove (fun _ => μ) i
  have hG := hF.comp_measurePreserving (MeasurePreserving.symm _ hmp)
  have hψ : Integrable (fun q : α × (Fin n → α) =>
      Var[fun t => F ((MeasurableEquiv.piFinSuccAbove (fun _ => α) i).symm (t, q.2)); μ])
      (μ.prod (Measure.pi fun _ : Fin n => μ)) :=
    measurePreserving_snd.integrable_comp_of_integrable (integrable_col_var hG)
  have hs : sliceVar μ F i = (fun q : α × (Fin n → α) =>
      Var[fun t => F ((MeasurableEquiv.piFinSuccAbove (fun _ => α) i).symm (t, q.2)); μ])
        ∘ MeasurableEquiv.piFinSuccAbove (fun _ => α) i := funext (sliceVar_eq F i)
  refine ⟨hs ▸ hmp.integrable_comp_of_integrable hψ, ?_⟩
  rw [hs]
  have h := integral_fun_snd (μ := μ) (ν := Measure.pi fun _ : Fin n => μ)
    (fun y => Var[fun t => F ((MeasurableEquiv.piFinSuccAbove (fun _ => α) i).symm (t, y)); μ])
  simp only [probReal_univ, one_smul] at h
  exact (hmp.integral_comp' _).trans h

/-- Efron-Stein inequality for a product probability measure. -/
theorem es_pi : ∀ (n : ℕ) (F : (Fin n → α) → ℝ), MemLp F 2 (Measure.pi fun _ : Fin n => μ) →
    Var[F; Measure.pi fun _ : Fin n => μ]
      ≤ ∑ i : Fin n, ∫ x, sliceVar μ F i x ∂Measure.pi fun _ : Fin n => μ
  | 0, F, _ => by
    have hF : ∀ x, F x = F (fun i => i.elim0) := fun x => congrArg F (Subsingleton.elim _ _)
    have : Var[F; Measure.pi fun _ : Fin 0 => μ]
        = Var[fun _ => F (fun i => i.elim0); Measure.pi fun _ : Fin 0 => μ] :=
      congrArg (variance · _) (funext hF)
    rw [this, variance_eq_integral aemeasurable_const]
    simp
  | n + 1, F, hF => by
    let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => α) 0
    have hmp : MeasurePreserving e (Measure.pi fun _ : Fin (n + 1) => μ)
        (μ.prod (Measure.pi fun _ : Fin n => μ)) := measurePreserving_piFinSuccAbove (fun _ => μ) 0
    have hmp' := MeasurePreserving.symm e hmp
    let G : α × (Fin n → α) → ℝ := fun q => F (e.symm q)
    have hG : MemLp G 2 (μ.prod (Measure.pi fun _ : Fin n => μ)) := hF.comp_measurePreserving hmp'
    have hvar : Var[F; Measure.pi fun _ : Fin (n + 1) => μ]
        = Var[G; μ.prod (Measure.pi fun _ : Fin n => μ)] := by
      rw [← hmp.variance_fun_comp hG.aemeasurable]
      simp [G]
    have hright : ∫ x, sliceVar μ F 0 x ∂Measure.pi (fun _ : Fin (n + 1) => μ)
        = ∫ y, Var[fun t => G (t, y); μ] ∂Measure.pi fun _ : Fin n => μ :=
      (integral_sliceVar hF 0).2
    have hW : ∀ j : Fin n, Integrable (fun q => sliceVar μ F j.succ (e.symm q))
        (μ.prod (Measure.pi fun _ : Fin n => μ)) := fun j =>
      hmp'.integrable_comp_of_integrable (integral_sliceVar hF j.succ).1
    have hW_eq : ∀ (j : Fin n) (s : α) (y : Fin n → α),
        sliceVar μ F j.succ (e.symm (s, y)) = sliceVar μ (fun z => G (s, z)) j y := by
      intro j s y
      simp [sliceVar, G, e, Fin.consEquiv, ← Fin.cons_update]
    have hint : ∀ j : Fin n, Integrable
        (fun s => ∫ y, sliceVar μ (fun z => G (s, z)) j y ∂Measure.pi fun _ : Fin n => μ) μ := by
      intro j
      simpa only [hW_eq] using (hW j).integral_prod_left
    have hleft : ∫ s, Var[fun y => G (s, y); Measure.pi fun _ : Fin n => μ] ∂μ
        ≤ ∑ j : Fin n, ∫ x, sliceVar μ F j.succ x ∂Measure.pi fun _ : Fin (n + 1) => μ := by
      calc _ ≤ ∫ s, ∑ j : Fin n, ∫ y, sliceVar μ (fun z => G (s, z)) j y
              ∂Measure.pi (fun _ : Fin n => μ) ∂μ :=
            integral_mono_ae (integral_slice_var hG).1
              (integrable_finsetSum _ fun j _ => hint j) (by
                filter_upwards [ae_slice_memLp hG] with s hs
                exact es_pi n _ hs)
        _ = ∑ j : Fin n, ∫ s, ∫ y, sliceVar μ (fun z => G (s, z)) j y
              ∂Measure.pi (fun _ : Fin n => μ) ∂μ := integral_finsetSum _ fun j _ => hint j
        _ = _ := by
          refine Finset.sum_congr rfl fun j _ => ?_
          simp_rw [← hW_eq]
          rw [← integral_prod (fun q => sliceVar μ F j.succ (e.symm q)) (hW j)]
          exact hmp'.integral_comp' (sliceVar μ F j.succ)
    have hES := es_prod hG
    rw [Fin.sum_univ_succ, hright, hvar]
    linarith

end Pi

/-- Efron-Stein for the standard Gaussian product law: `Var F ≤ Σ_i E[Var_i F]`. -/
theorem efron_stein {n : ℕ} {F : (Fin n → ℝ) → ℝ} (hF : MemLp F 2 (stdPi n)) :
    Var[F; stdPi n] ≤ ∑ i : Fin n,
      ∫ x, Var[fun t => F (Function.update x i t); gaussianReal 0 1] ∂stdPi n :=
  es_pi n F hF

end TensorEngine.Poincare
