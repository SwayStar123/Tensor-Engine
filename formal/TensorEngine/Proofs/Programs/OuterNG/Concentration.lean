import TensorEngine.Proofs.Programs.OuterNG.Partials
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Entry
import Mathlib.Analysis.Calculus.ContDiff.FiniteDimension
import Mathlib.Analysis.Calculus.ParametricIntegral
import Mathlib.Data.List.OfFn
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

open MeasureTheory Filter Topology
open scoped ENNReal ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

/-- The squared L²ᵏ norm grows by at most 2k−1 times the squared norm of a martingale increment. -/
theorem even_moment_increment {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (k : ℕ) (hk : 0 < k) (S D : Ω → ℝ) (hS : Measurable S) (hD : Measurable D)
    (hs : Integrable (fun w => |S w| ^ (2 * k)) μ) (hd : Integrable (fun w => |D w| ^ (2 * k)) μ)
    (hc : ∫ w, S w ^ (2 * k - 1) * D w ∂μ = 0) :
    (∫ w, |S w + D w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) ≤
      (∫ w, |S w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) +
        (2 * (k : ℝ) - 1) * (∫ w, |D w| ^ (2 * k) ∂μ) ^ (1 / (k : ℝ)) := by
  sorry

/-- A product martingale turns single-entry replacement costs into centered moments. -/
theorem centered_moment_of_replacements {M n : ℕ} (ν : Idx M n → Measure ℝ)
    [∀ e, IsProbabilityMeasure (ν e)] (F : (Idx M n → ℝ) → ℝ) (hF : Measurable F)
    (k : ℕ) (hk : 0 < k) (hi : Integrable (fun W => |F W| ^ (2 * k)) (prodLaw ν))
    (B : ℝ) (hB : 0 ≤ B)
    (h : ∀ e, ∫ z, |F z.1 - F (Function.update z.1 e z.2)| ^ (2 * k)
      ∂((prodLaw ν).prod (ν e)) ≤ B) :
    ∫ W, |F W - ∫ U, F U ∂prodLaw ν| ^ (2 * k) ∂prodLaw ν ≤
      ((2 * (k : ℝ) - 1) * Fintype.card (Idx M n)) ^ k * B := by
  sorry

/-- Resample via the zero entry so the other entries retain their product law. -/
theorem replacement_moment {M d : ℕ} {m : ℕ → ℝ}
    (F : (n : ℕ) → (Fin d → ℝ) → (Idx M n → ℝ) → ℝ)
    (hF : ParamTame m (fun n (_ : Unit) c W => F n c W))
    (hD : ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (F n c) W))
    (l : List (Fin d)) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), ∀ n, 0 < n → ∀ (ν : Idx M n → Measure ℝ),
      (∀ e, InClass m (ν e)) → ∀ e c,
      let G := fun W => scalarPartial l (fun u => F n u W) c
      ∫ z, |G z.1 - G (Function.update z.1 e z.2)| ^ (2 * k) ∂((prodLaw ν).prod (ν e))
        ≤ C * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := by
  sorry

variable {M V d K : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M)
    {f : (Fin (K + K) → ℝ) → ℝ}

/-- Center the executed scalar at its own expectation with the scalar parameters held fixed. -/
def readoutMean (f : (Fin (K + K) → ℝ) → ℝ) (n : ℕ) (c : Fin d → ℝ) : ℝ :=
  ∫ x, P.avg f c x ∂drawLaw E V n

/-- Scalar jets are smooth in the parameter. -/
private theorem contDiff_scalarJet {d : ℕ} (l : List (Fin d))
    {F : (Fin d → ℝ) → ℝ} (hF : ContDiff ℝ ∞ F) : ContDiff ℝ ∞ (scalarPartial l F) := by
  induction l generalizing F with
  | nil => exact hF
  | cons a l ih =>
    exact ih ((hF.fderiv_right (m := ∞) le_rfl).clm_apply contDiff_const)

/-- Average the absolute-value FTC inequality over the choice of base point. -/
private theorem interval_jet_bound {G G' : ℝ → ℝ} (hG : Continuous G) (hG' : Continuous G')
    (hderiv : ∀ y, HasDerivAt G (G' y) y) {b x : ℝ} (hx : x ∈ Set.Icc b (b + 1)) :
    |G x| ≤ (∫ y in Set.Icc b (b + 1), |G y|) + ∫ y in Set.Icc b (b + 1), |G' y| := by
  have hb : b ≤ b + 1 := by linarith
  have hi : IntegrableOn (fun y => |G' y|) (Set.Icc b (b + 1)) :=
    (continuous_abs.comp hG').continuousOn.integrableOn_compact isCompact_Icc
  let B := ∫ y in Set.Icc b (b + 1), |G' y|
  have hdiff (u v : ℝ) (hu : b ≤ u) (hv : v ≤ b + 1) (huv : u ≤ v) :
      |G v - G u| ≤ B := by
    rw [← intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => hderiv y)
      (hG'.intervalIntegrable u v)]
    refine (intervalIntegral.abs_integral_le_integral_abs huv).trans ?_
    rw [intervalIntegral.integral_of_le huv, ← integral_Icc_eq_integral_Ioc]
    exact setIntegral_mono_set hi (ae_of_all _ fun _ => abs_nonneg _)
      (ae_of_all _ fun _ hy => Set.Icc_subset_Icc hu hv hy)
  have hpoint (y : ℝ) (hy : y ∈ Set.Icc b (b + 1)) : |G x| ≤ |G y| + B := by
    have hxy : |G x - G y| ≤ B := by
      rcases le_total y x with hyx | hxy
      · exact hdiff y x hy.1 hx.2 hyx
      · rw [abs_sub_comm]
        exact hdiff x y hx.1 hy.2 hxy
    calc
      |G x| = |(G x - G y) + G y| := by rw [sub_add_cancel]
      _ ≤ |G x - G y| + |G y| := abs_add_le _ _
      _ ≤ |G y| + B := by linarith
  have hint := (continuous_abs.comp hG).intervalIntegrable b (b + 1)
  have h := intervalIntegral.integral_mono_on hb
    (intervalIntegrable_const (c := |G x|)) (hint.add (intervalIntegrable_const (c := B))) hpoint
  rw [intervalIntegral.integral_add hint (intervalIntegrable_const (c := B)),
    intervalIntegral.integral_const, intervalIntegral.integral_const,
    intervalIntegral.integral_of_le hb, ← integral_Icc_eq_integral_Ioc] at h
  simpa [show b + 1 - b = 1 by ring, B] using h

/-- Inserting a fixed head shifts each differentiated coordinate by one. -/
private theorem scalarJet_finCons {d : ℕ} (l : List (Fin d))
    {F : (Fin (d + 1) → ℝ) → ℝ} (hF : ContDiff ℝ ∞ F) (s : ℝ) :
    scalarPartial l (fun y => F (Fin.cons s y)) =
      fun y => scalarPartial (l.map Fin.succ) F (Fin.cons s y) := by
  induction l generalizing F with
  | nil => rfl
  | cons a l ih =>
    let L : (Fin d → ℝ) →L[ℝ] (Fin (d + 1) → ℝ) :=
      ContinuousLinearMap.pi (Fin.cons 0 (fun j => ContinuousLinearMap.proj j))
    have hcons (y : Fin d → ℝ) :
        HasFDerivAt (fun v => Fin.cons s v) L y := by
      dsimp only [L]
      apply hasFDerivAt_pi.mpr
      intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · simpa only [Fin.cons_zero] using hasFDerivAt_const (𝕜 := ℝ) s y
      · simpa only [Fin.cons_succ] using
          (show HasFDerivAt (fun v : Fin d → ℝ => v j) (ContinuousLinearMap.proj j) y from
            (ContinuousLinearMap.proj j).hasFDerivAt)
    have hdir : L (Pi.single a 1) = Pi.single a.succ 1 := by
      funext i
      refine Fin.cases ?_ (fun j => ?_) i
      · simp [L, Pi.single_apply, Fin.succ_ne_zero]
      · simp [L, Pi.single_apply]
    have hp : pdv (fun y => F (Fin.cons s y)) a = fun y => pdv F a.succ (Fin.cons s y) := by
      funext y
      rw [pdv, ((hF.differentiable (by simp) (Fin.cons s y)).hasFDerivAt.comp y (hcons y)).fderiv]
      change fderiv ℝ F (Fin.cons s y) (L (Pi.single a 1)) = _
      rw [hdir] <;> rfl
    simp only [scalarPartial, List.map_cons, hp]
    exact ih (contDiff_scalarJet [a.succ] hF)

/-- Iterated one-dimensional FTC bounds a cube supremum by integrals of its mixed partials. -/
theorem unit_cube_jet_bound {d : ℕ} (F : (Fin d → ℝ) → ℝ) (hF : ContDiff ℝ ∞ F)
    (b x : Fin d → ℝ) (hx : x ∈ Set.Icc b (b + 1)) :
    |F x| ≤ ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d,
      ∫ u in Set.Icc b (b + 1), |scalarPartial (List.ofFn t) F u| := by
  classical
  induction d with
  | zero =>
    have hcube : Set.Icc b (b + 1) = Set.univ := by
      ext y
      exact iff_of_true ⟨le_of_eq (Subsingleton.elim _ _), le_of_eq (Subsingleton.elim _ _)⟩
        (Set.mem_univ y)
    simp [hcube, Measure.volume_pi_eq_dirac x, scalarPartial]
  | succ d ih =>
    let μ := (volume : Measure ℝ).restrict (Set.Icc (b 0) (b 0 + 1))
    let ν := (volume : Measure (Fin d → ℝ)).restrict (Set.Icc (Fin.tail b) (Fin.tail b + 1))
    let ρ := (volume : Measure (Fin (d + 1) → ℝ)).restrict (Set.Icc b (b + 1))
    have hproduct {j : ℕ} (v : Fin j → ℝ) :
        (volume : Measure (Fin j → ℝ)).restrict (Set.Icc v (v + 1)) =
          Measure.pi (fun i => (volume : Measure ℝ).restrict (Set.Icc (v i) (v i + 1))) := by
      rw [← Set.pi_univ_Icc, volume_pi, Measure.restrict_pi_pi]
    let e : ℝ × (Fin d → ℝ) ≃ᵐ (Fin (d + 1) → ℝ) :=
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) 0).symm
    have he : MeasurePreserving e (μ.prod ν) ρ := by
      rw [show ν = _ from hproduct (Fin.tail b), show ρ = _ from hproduct b]
      simpa only [e, μ, Fin.zero_succAbove] using
        (measurePreserving_piFinSuccAbove
          (fun i => (volume : Measure ℝ).restrict (Set.Icc (b i) (b i + 1))) 0).symm
    have heq (z : ℝ × (Fin d → ℝ)) : e z = Fin.cons z.1 z.2 := by
      simp only [e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Equiv.coe_fn_mk,
        Fin.insertNth_zero']
    have hsplit (J : (Fin (d + 1) → ℝ) → ℝ) (hJ : Continuous J) :
        Integrable (fun s => ∫ y, J (Fin.cons s y) ∂ν) μ ∧
          (∫ s, ∫ y, J (Fin.cons s y) ∂ν ∂μ) = ∫ u, J u ∂ρ := by
      have hI : Integrable J ρ := hJ.continuousOn.integrableOn_compact isCompact_Icc
      have hprod : Integrable (fun p : ℝ × (Fin d → ℝ) => J (Fin.cons p.1 p.2)) (μ.prod ν) := by
        simpa only [Function.comp_apply, heq] using (he.integrable_comp_emb e.measurableEmbedding).2 hI
      refine ⟨hprod.integral_prod_left, ?_⟩
      rw [← he.integral_comp' J]
      simpa only [heq] using (integral_prod _ hprod).symm
    have htail : Fin.tail x ∈ Set.Icc (Fin.tail b) (Fin.tail b + 1) :=
      ⟨fun i => hx.1 i.succ, fun i => hx.2 i.succ⟩
    have hleft (s : ℝ) : ContDiff ℝ ∞ (fun y : Fin d → ℝ => Fin.cons s y) := by
      apply contDiff_pi.mpr
      intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · simpa only [Fin.cons_zero] using
          (contDiff_const : ContDiff ℝ ∞ (fun _ : Fin d → ℝ => s))
      · simpa only [Fin.cons_succ] using contDiff_apply ℝ ℝ j
    have hright : ContDiff ℝ ∞ (fun s : ℝ => Fin.cons s (Fin.tail x)) := by
      apply contDiff_pi.mpr
      intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · simpa only [Fin.cons_zero] using (contDiff_id : ContDiff ℝ ∞ (fun s : ℝ => s))
      · simpa only [Fin.cons_succ] using
          (contDiff_const : ContDiff ℝ ∞ (fun _ : ℝ => Fin.tail x j))
    have hslice (J : (Fin (d + 1) → ℝ) → ℝ) (hJ : ContDiff ℝ ∞ J) :
        (∫ s, |J (Fin.cons s (Fin.tail x))| ∂μ) ≤
          ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d, ∫ u,
            |scalarPartial (List.ofFn (Fin.succ ∘ t)) J u| ∂ρ := by
      let A (r : ℕ) (t : Fin r → Fin d) (s : ℝ) :=
        ∫ y, |scalarPartial (List.ofFn (Fin.succ ∘ t)) J (Fin.cons s y)| ∂ν
      have hA (r : ℕ) (t : Fin r → Fin d) := hsplit
        (fun u => |scalarPartial (List.ofFn (Fin.succ ∘ t)) J u|)
        (continuous_abs.comp (contDiff_scalarJet _ hJ).continuous)
      have hI : Integrable (fun s => |J (Fin.cons s (Fin.tail x))|) μ :=
        (continuous_abs.comp (hJ.comp hright).continuous).continuousOn.integrableOn_compact isCompact_Icc
      have hsum : Integrable (fun s => ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d, A r t s) μ :=
        integrable_finsetSum _ fun r _ => integrable_finsetSum _ fun t _ => (hA r t).1
      refine (integral_mono hI hsum (fun s => ?_)).trans_eq ?_
      · have h := ih (fun y => J (Fin.cons s y)) (hJ.comp (hleft s)) _ _ htail
        simpa only [A, ν, scalarJet_finCons _ hJ s, Function.comp_def, ← List.ofFn_comp'] using h
      · rw [integral_finsetSum _ (fun r _ => integrable_finsetSum _ fun t _ => (hA r t).1)]
        refine Finset.sum_congr rfl fun r _ => ?_
        rw [integral_finsetSum _ (fun t _ => (hA r t).1)]
        exact Finset.sum_congr rfl fun t _ => (hA r t).2
    have hderiv (s : ℝ) :
        HasDerivAt (fun v => F (Fin.cons v (Fin.tail x))) (pdv F 0 (Fin.cons s (Fin.tail x))) s := by
      have hlin : HasDerivAt (fun v => Fin.cons v (Fin.tail x)) (Pi.single 0 1) s := by
        apply hasDerivAt_pi.mpr
        intro i
        refine Fin.cases ?_ (fun j => ?_) i
        · simpa [Pi.single_apply] using hasDerivAt_id s
        · simpa [Pi.single_apply] using hasDerivAt_const s (Fin.tail x j)
      exact (hF.differentiable (by simp) _).hasFDerivAt.comp_hasDerivAt s hlin
    have hd0 : ContDiff ℝ ∞ (pdv F 0) := contDiff_scalarJet [0] hF
    have hline := interval_jet_bound (hF.comp hright).continuous (hd0.comp hright).continuous
      hderiv (show x 0 ∈ Set.Icc (b 0) (b 0 + 1) from ⟨hx.1 0, hx.2 0⟩)
    rw [Fin.cons_self_tail] at hline
    let T (r : ℕ) (t : Fin r → Fin (d + 1)) := ∫ u, |scalarPartial (List.ofFn t) F u| ∂ρ
    let A (r : ℕ) := ∑ t : Fin r → Fin d, T r (Fin.succ ∘ t)
    let B (r : ℕ) := ∑ t : Fin r → Fin d, T (r + 1) (Fin.cons 0 (Fin.succ ∘ t))
    have hT (r : ℕ) (t : Fin r → Fin (d + 1)) : 0 ≤ T r t := integral_nonneg fun _ => abs_nonneg _
    have hsum {ι : Type} [Fintype ι] (r : ℕ) (j : ι → (Fin r → Fin (d + 1)))
        (hj : Function.Injective j) : ∑ t, T r (j t) ≤ ∑ t, T r t := by
      calc
        ∑ t, T r (j t) = ∑ t ∈ Finset.univ.image j, T r t := by
          rw [Finset.sum_image (fun _ _ _ _ hab => hj hab)]
        _ ≤ ∑ t, T r t :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun t _ _ => hT r t)
    have hshift {r : ℕ} : Function.Injective (fun t : Fin r → Fin d => Fin.succ ∘ t) := by
      intro a b h
      exact funext fun i => Fin.succ_inj.mp (congrFun h i)
    have hAB (r : ℕ) : A (r + 1) + B r ≤ ∑ t, T (r + 1) t := by
      let j : (Fin (r + 1) → Fin d) ⊕ (Fin r → Fin d) → (Fin (r + 1) → Fin (d + 1)) :=
        Sum.elim (fun t => Fin.succ ∘ t) (fun t => Fin.cons 0 (Fin.succ ∘ t))
      have hj : Function.Injective j := by
        rintro (a | a) (b | b) h
        · exact congrArg Sum.inl (hshift h)
        · exact (Fin.succ_ne_zero (a 0) (by simpa [j] using congrFun h 0)).elim
        · exact (Fin.succ_ne_zero (b 0) (by simpa [j] using (congrFun h 0).symm)).elim
        · exact congrArg Sum.inr (hshift (Fin.cons_right_injective 0 h))
      simpa only [Fintype.sum_sum_type, j, Sum.elim_inl, Sum.elim_inr, A, B] using hsum (r + 1) j hj
    have ha : (∫ s, |F (Fin.cons s (Fin.tail x))| ∂μ) ≤ ∑ r ∈ Finset.range (d + 1), A r :=
      hslice F hF
    have hb : (∫ s, |pdv F 0 (Fin.cons s (Fin.tail x))| ∂μ) ≤ ∑ r ∈ Finset.range (d + 1), B r := by
      simpa only [B, T, List.ofFn_cons, scalarPartial] using hslice (pdv F 0) hd0
    calc
      |F x| ≤ (∑ r ∈ Finset.range (d + 1), A r) + ∑ r ∈ Finset.range (d + 1), B r :=
        hline.trans (add_le_add ha hb)
      _ ≤ (∑ r ∈ Finset.range (d + 2), A r) + ∑ r ∈ Finset.range (d + 1), B r := by
        rw [Finset.sum_range_succ A (d + 1)]
        have hA : 0 ≤ A (d + 1) := Finset.sum_nonneg fun t _ => hT (d + 1) (Fin.succ ∘ t)
        exact add_le_add_right (le_add_of_nonneg_right hA) _
      _ = A 0 + ∑ r ∈ Finset.range (d + 1), (A (r + 1) + B r) := by
        rw [Finset.sum_range_succ' A (d + 1), Finset.sum_add_distrib]
        ring
      _ ≤ ∑ r ∈ Finset.range (d + 2), ∑ t, T r t := by
        rw [Finset.sum_range_succ' (fun r => ∑ t, T r t) (d + 1)]
        rw [add_comm (A 0)]
        exact add_le_add (Finset.sum_le_sum fun r _ => hAB r) (hsum 0 _ hshift)

/-- Concatenating jet lists applies the right list after the left list. -/
private theorem scalarJet_append {d : ℕ} (l r : List (Fin d)) (F : (Fin d → ℝ) → ℝ) :
    scalarPartial (l ++ r) F = scalarPartial r (scalarPartial l F) := by
  induction l generalizing F with
  | nil => rfl
  | cons a l ih => exact ih (pdv F a)

/-- A derivative on the scalar tuple is determined by its coordinate values. -/
private theorem linear_apply_eq_sum {d : ℕ} (L : (Fin d → ℝ) →L[ℝ] ℝ) (v : Fin d → ℝ) :
    L v = ∑ a, v a * L (Pi.single a 1) := by
  have hv : (∑ a, v a • Pi.single a (1 : ℝ)) = v := by
    funext j
    rw [Finset.sum_apply]
    refine (Finset.sum_eq_single j (fun a _ ha => ?_) (by simp)).trans ?_
    · simp [Pi.smul_apply, Pi.single_apply, ha, Ne.symm ha]
    · simp
  calc
    L v = L (∑ a, v a • Pi.single a 1) := congrArg L hv.symm
    _ = ∑ a, v a * L (Pi.single a 1) := by simp [map_sum, smul_eq_mul]

/-- The sum of absolute coordinate derivatives bounds the operator norm for the sup norm. -/
private theorem linear_norm_le_coord_sum {d : ℕ} (L : (Fin d → ℝ) →L[ℝ] ℝ) :
    ‖L‖ ≤ ∑ a, |L (Pi.single a 1)| := by
  refine L.opNorm_le_bound (Finset.sum_nonneg fun _ _ => abs_nonneg _) fun v => ?_
  calc
    ‖L v‖ = |∑ a, v a * L (Pi.single a 1)| := by rw [linear_apply_eq_sum, Real.norm_eq_abs]
    _ ≤ ∑ a, |v a * L (Pi.single a 1)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ (∑ a, |L (Pi.single a 1)|) * ‖v‖ := by
      rw [Finset.sum_mul]
      refine Finset.sum_le_sum fun a _ => ?_
      rw [abs_mul, mul_comm |v a|]
      exact mul_le_mul_of_nonneg_left (by simpa only [Real.norm_eq_abs] using norm_le_pi_norm v a)
        (abs_nonneg _)

/-- A parameter section differentiates in the first factor of the product. -/
private theorem hasFDerivAt_section {A : Type*} [NormedAddCommGroup A] [NormedSpace ℝ A]
    {d : ℕ} {H : (Fin d → ℝ) × A → ℝ} (hH : ContDiff ℝ ∞ H) (c : Fin d → ℝ) (w : A) :
    HasFDerivAt (fun u => H (u, w))
      ((fderiv ℝ H (c, w)).comp (ContinuousLinearMap.inl ℝ (Fin d → ℝ) A)) c := by
  have hsection : HasFDerivAt (fun u : Fin d → ℝ => (u, w))
      (ContinuousLinearMap.inl ℝ (Fin d → ℝ) A) c := by
    exact (hasFDerivAt_id (𝕜 := ℝ) c).prodMk (hasFDerivAt_const w c)
  exact ((hH.differentiable (by simp) (c, w)).hasFDerivAt).comp c hsection

/-- Taking a fixed parameter jet preserves joint smoothness. -/
private theorem contDiff_scalarPartial {A : Type*} [NormedAddCommGroup A] [NormedSpace ℝ A]
    {d : ℕ} (l : List (Fin d)) {H : (Fin d → ℝ) × A → ℝ} (hH : ContDiff ℝ ∞ H) :
    ContDiff ℝ ∞ (fun z => scalarPartial l (fun u => H (u, z.2)) z.1) := by
  induction l generalizing H with
  | nil => exact hH
  | cons a l ih =>
    let J := fun z => fderiv ℝ H z (Pi.single a 1, 0)
    have hJ : ContDiff ℝ ∞ J := (hH.fderiv_right (m := ∞) le_rfl).clm_apply contDiff_const
    have hsection (w : A) : pdv (fun u => H (u, w)) a = fun u => J (u, w) := by
      funext u
      rw [pdv, (hasFDerivAt_section hH u w).fderiv] <;> rfl
    convert ih hJ using 1
    funext z
    exact congrArg (fun G => scalarPartial l G z.1) (hsection z.2)

/-- Integrate smooth jets using a local envelope obtained from their cube averages. -/
private theorem integrated_jet_smooth {Ω : Type*} [NormedAddCommGroup Ω] [NormedSpace ℝ Ω]
    [MeasurableSpace Ω] [BorelSpace Ω] [SecondCountableTopology Ω]
    {d : ℕ} (μ : Measure Ω) [IsFiniteMeasure μ] {H : (Fin d → ℝ) × Ω → ℝ}
    (hH : ContDiff ℝ ∞ H)
    (hMom : ∀ l : List (Fin d), ∃ (C : ℝ) (D : ℕ), ∀ c,
      Integrable (fun w => |scalarPartial l (fun u => H (u, w)) c|) μ ∧
      ∫ w, |scalarPartial l (fun u => H (u, w)) c| ∂μ ≤ C * (1 + ‖c‖) ^ D) :
    ContDiff ℝ ∞ (fun c => ∫ w, H (c, w) ∂μ) ∧
      ∀ l c, scalarPartial l (fun u => ∫ w, H (u, w) ∂μ) c =
        ∫ w, scalarPartial l (fun u => H (u, w)) c ∂μ := by
  classical
  let J (l : List (Fin d)) (z : (Fin d → ℝ) × Ω) := scalarPartial l (fun u => H (u, z.2)) z.1
  let G (l : List (Fin d)) (u : Fin d → ℝ) := ∫ w, J l (u, w) ∂μ
  have hJ (l : List (Fin d)) : ContDiff ℝ ∞ (J l) := contDiff_scalarPartial l hH
  have hJc (l : List (Fin d)) (u : Fin d → ℝ) : Continuous (fun w => J l (u, w)) :=
    (hJ l).continuous.comp (continuous_const.prodMk continuous_id)
  have hI (l : List (Fin d)) (u : Fin d → ℝ) : Integrable (fun w => J l (u, w)) μ := by
    obtain ⟨C, D, hCD⟩ := hMom l
    exact ((hCD u).1).mono' (hJc l u).aestronglyMeasurable
      (ae_of_all _ fun _ => (Real.norm_eq_abs _).le)
  have hD (l : List (Fin d)) (c : Fin d → ℝ) : ∃ L : (Fin d → ℝ) →L[ℝ] ℝ,
      HasFDerivAt (G l) L c ∧ ∀ v, L v = ∑ a, v a * G (l ++ [a]) c := by
    let b : Fin d → ℝ := fun i => c i - 1 / 2
    let s := Set.Icc b (b + 1)
    let ν := (volume : Measure (Fin d → ℝ)).restrict s
    have hsub : Metric.ball c (1 / 2 : ℝ) ⊆ s := by
      intro u hu
      have hdist : ‖u - c‖ < (1 / 2 : ℝ) := by simpa only [Metric.mem_ball, dist_eq_norm] using hu
      have hcoord (i : Fin d) : |u i - c i| < (1 / 2 : ℝ) :=
        lt_of_le_of_lt (by simpa only [Pi.sub_apply, Real.norm_eq_abs] using norm_le_pi_norm (u - c) i) hdist
      refine ⟨fun i => ?_, fun i => ?_⟩
      · change c i - 1 / 2 ≤ u i
        linarith [(abs_lt.mp (hcoord i)).1]
      · change u i ≤ c i - 1 / 2 + 1
        linarith [(abs_lt.mp (hcoord i)).2]
    have hN : s ∈ 𝓝 c := Filter.mem_of_superset (Metric.ball_mem_nhds c (by norm_num)) hsub
    have hsize (u : Fin d → ℝ) (hu : u ∈ s) : ‖u‖ ≤ ‖b‖ + 1 := by
      have hb₀ : 0 ≤ ‖b‖ + 1 := by positivity
      apply (pi_norm_le_iff_of_nonneg hb₀).2
      intro i
      rw [Real.norm_eq_abs, abs_le]
      have hb : |b i| ≤ ‖b‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm b i
      have hlo : b i ≤ u i := hu.1 i
      have hhi : u i ≤ b i + 1 := hu.2 i
      exact ⟨by linarith [(abs_le.mp hb).1], by linarith [(abs_le.mp hb).2]⟩
    have hInt (l' : List (Fin d)) : Integrable (fun w => ∫ u, |J l' (u, w)| ∂ν) μ := by
      obtain ⟨C, D, hCD⟩ := hMom l'
      have hj : AEStronglyMeasurable (fun z => |J l' z|) (ν.prod μ) :=
        (continuous_abs.comp (hJ l').continuous).aestronglyMeasurable
      have hu : Integrable (fun u => ∫ w, |J l' (u, w)| ∂μ) ν := by
        let A := max C 0 * (1 + (‖b‖ + 1)) ^ D
        have hA : Integrable (fun _ => A) ν :=
          continuousOn_const.integrableOn_compact (μ := volume) isCompact_Icc
        refine hA.mono' hj.integral_prod_right' ?_
        filter_upwards [ae_restrict_mem (μ := (volume : Measure (Fin d → ℝ)))
          (measurableSet_Icc : MeasurableSet s)] with u hu
        rw [Real.norm_of_nonneg (integral_nonneg fun _ => abs_nonneg _)]
        calc
          (∫ w, |J l' (u, w)| ∂μ) ≤ C * (1 + ‖u‖) ^ D := (hCD u).2
          _ ≤ A :=
            mul_le_mul (le_max_left _ _)
              (pow_le_pow_left₀ (by positivity) (add_le_add_left (hsize u hu) 1) D)
              (by positivity) (le_max_right _ _)
      have hprod : Integrable (fun z => |J l' z|) (ν.prod μ) :=
        (integrable_prod_iff hj).2
          ⟨ae_of_all _ fun u => (hCD u).1, by simpa only [Real.norm_eq_abs, abs_abs] using hu⟩
      exact hprod.integral_prod_right
    let L (u : Fin d → ℝ) (w : Ω) :=
      (fderiv ℝ (J l) (u, w)).comp (ContinuousLinearMap.inl ℝ (Fin d → ℝ) Ω)
    have hL : Continuous (fun z : (Fin d → ℝ) × Ω => L z.1 z.2) :=
      ((hJ l).continuous_fderiv (by simp)).clm_comp continuous_const
    have hcoord (u : Fin d → ℝ) (w : Ω) (a : Fin d) : L u w (Pi.single a 1) = J (l ++ [a]) (u, w) := by
      change L u w (Pi.single a 1) = scalarPartial (l ++ [a]) (fun v => H (v, w)) u
      rw [scalarJet_append]
      change L u w (Pi.single a 1) = pdv (fun v => J l (v, w)) a u
      rw [pdv, (hasFDerivAt_section (hJ l) u w).fderiv] <;> rfl
    let B (a : Fin d) (r : ℕ) (t : Fin r → Fin d) (w : Ω) :=
      ∫ u, |J ((l ++ [a]) ++ List.ofFn t) (u, w)| ∂ν
    let U (w : Ω) := ∑ a : Fin d, ∑ r ∈ Finset.range (d + 1), ∑ t : Fin r → Fin d, B a r t w
    have hU : Integrable U μ := integrable_finsetSum _ fun a _ =>
      integrable_finsetSum _ fun r _ => integrable_finsetSum _ fun t _ => hInt _
    have hbound (w : Ω) (u : Fin d → ℝ) (hu : u ∈ s) : ‖L u w‖ ≤ U w := by
      refine (linear_norm_le_coord_sum _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [hcoord]
      have h := unit_cube_jet_bound (fun v => J (l ++ [a]) (v, w))
        ((hJ _).comp (contDiff_id.prodMk contDiff_const)) b u hu
      simpa only [B, ν, s, J, scalarJet_append] using h
    have hLc : AEStronglyMeasurable (L c) μ :=
      (hL.comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
    have hLI : Integrable (L c) μ := hU.mono' hLc
      (ae_of_all _ fun w => hbound w c (hsub (Metric.mem_ball_self (by norm_num))))
    have hdx : HasFDerivAt (G l) (∫ w, L c w ∂μ) c :=
      hasFDerivAt_integral_of_dominated_of_fderiv_le (F := fun u w => J l (u, w))
        hN (Eventually.of_forall fun u => (hJc l u).aestronglyMeasurable) (hI l c) hLc
        (ae_of_all _ hbound) hU (ae_of_all _ fun w u _ => hasFDerivAt_section (hJ l) u w)
    refine ⟨_, hdx, fun v => ?_⟩
    calc
      (∫ w, L c w ∂μ) v = ∫ w, L c w v ∂μ := ContinuousLinearMap.integral_apply hLI v
      _ = ∫ w, ∑ a, v a * J (l ++ [a]) (c, w) ∂μ := by
        apply integral_congr_ae (ae_of_all _ fun w => ?_)
        simp only [linear_apply_eq_sum (L c w) v, hcoord]
      _ = ∑ a, v a * G (l ++ [a]) c := by
        rw [integral_finsetSum _ (fun a _ => (hI (l ++ [a]) c).const_mul (v a))]
        simp only [G, integral_const_mul]
  have hFderiv (l : List (Fin d)) : Differentiable ℝ (G l) ∧
      ∀ c v, fderiv ℝ (G l) c v = ∑ a, v a * G (l ++ [a]) c := by
    refine ⟨fun c => ?_, fun c v => ?_⟩
    · obtain ⟨L, hL, _⟩ := hD l c
      exact hL.differentiableAt
    · obtain ⟨L, hL, he⟩ := hD l c
      rw [hL.fderiv, he]
  have hSmooth : ∀ q : ℕ, ∀ l : List (Fin d), ContDiff ℝ q (G l) := by
    intro q
    induction q with
    | zero =>
      intro l
      exact contDiff_zero.2 (hFderiv l).1.continuous
    | succ q ih =>
      intro l
      rw [Nat.cast_succ, contDiff_succ_iff_fderiv_apply]
      refine ⟨(hFderiv l).1, by simp, fun v => ?_⟩
      simp only [(hFderiv l).2]
      exact ContDiff.sum fun a _ => contDiff_const.mul (ih (l ++ [a]))
  have hpdv (l : List (Fin d)) (a : Fin d) : pdv (G l) a = G (l ++ [a]) := by
    funext c
    rw [pdv, (hFderiv l).2, Fintype.sum_eq_single a]
    · simp
    · intro j hj
      simp [Pi.single_apply, hj, Ne.symm hj]
  have hcomm (l l' : List (Fin d)) : scalarPartial l (G l') = G (l' ++ l) := by
    induction l generalizing l' with
    | nil => simp only [scalarPartial, List.append_nil]
    | cons a l ih =>
      rw [scalarPartial, hpdv, ih, List.append_assoc]
  exact ⟨contDiff_infty.2 fun q => hSmooth q [], fun l c => congrFun (hcomm l []) c⟩

/-- Original and completion entries share one moment class. -/
private theorem encodedEntry_inClass : ∃ m : ℕ → ℝ, ∀ n e, InClass m (encodedEntry E V n e) := by
  obtain ⟨m, hm⟩ := E.moments
  obtain ⟨m', hmono, hGaussian⟩ := exists_inClass_gaussian m
  refine ⟨m', fun n e => ?_⟩
  unfold encodedEntry
  split
  · exact hmono _ (hm _ _)
  · exact hGaussian

/-- A completion with zero residual gives measurable primitive jets. -/
private theorem readoutJet_regular (n : ℕ)
    (h : ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × (Idx ((M + 1) + V) n → ℝ) =>
      P.encoded.avg f z.1 n z.2)) :
    (∀ x : PrimitiveDraw M V n, ContDiff ℝ ∞ (fun u => P.avg f u x)) ∧
      ∀ (l : List (Fin d)) c, Measurable (fun x : PrimitiveDraw M V n =>
        scalarPartial l (fun u => P.avg f u x) c) := by
  obtain ⟨lift, hlaw, hmatch⟩ := gaussian_completion M V n
  have havg (x : PrimitiveDraw M V n) : (fun u => P.avg f u x) =
      (fun u => P.encoded.avg f u n (lift (x, 0))) :=
    funext fun u => (avg_of_completion P (hmatch x 0) f u).symm
  refine ⟨fun x => ?_, fun l c => ?_⟩
  · rw [havg x]
    exact h.comp (contDiff_id.prodMk contDiff_const)
  · have hJ : Measurable (fun W : Idx ((M + 1) + V) n → ℝ =>
        scalarPartial l (fun u => P.encoded.avg f u n W) c) :=
      ((contDiff_scalarPartial l h).continuous.comp (continuous_const.prodMk continuous_id)).measurable
    have hl : Measurable (fun x : PrimitiveDraw M V n => lift (x, 0)) :=
      hlaw.measurable.comp (measurable_id.prodMk measurable_const)
    convert hJ.comp hl using 1
    exact funext fun x => congrArg (fun F => scalarPartial l F c) (havg x)

/-- The encoded and decoded executions agree at every fixed jet. -/
private theorem readoutJet_readDraw {n : ℕ} (l : List (Fin d)) (c : Fin d → ℝ)
    (W : Idx ((M + 1) + V) n → ℝ) :
    scalarPartial l (fun u => P.encoded.avg f u n W) c =
      scalarPartial l (fun u => P.avg f u (readDraw W)) c :=
  congrArg (fun F => scalarPartial l F c) (funext fun u => avg_readDraw P f u W)

/-- Finite-width expectation commutes with scalar differentiation and has uniform polynomial slope. -/
theorem mean_scalar_stability (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) :
    (∀ n, ContDiff ℝ ∞ (readoutMean P E f n)) ∧
    (∀ n (l : List (Fin d)) c, scalarPartial l (readoutMean P E f n) c =
      ∫ x, scalarPartial l (fun u => P.avg f u x) c ∂drawLaw E V n) ∧
    ∃ (B : ℝ) (D : ℕ), ∀ n c c',
      |readoutMean P E f n c - readoutMean P E f n c'| ≤ B * (1 + ‖c‖ + ‖c'‖) ^ D * ‖c - c'‖ := by
  classical
  obtain ⟨m, hν⟩ := encodedEntry_inClass (V := V) E
  obtain ⟨hF, _⟩ := readout_partials P.encoded hs hf m
  let μ (n : ℕ) := prodLaw (encodedEntry E V n)
  have htrans (n : ℕ) (l : List (Fin d)) (c : Fin d → ℝ) :
      (∫ W, scalarPartial l (fun u => P.encoded.avg f u n W) c ∂μ n) =
        ∫ x, scalarPartial l (fun u => P.avg f u x) c ∂drawLaw E V n := by
    have hp := readDraw_preserving E V n
    have hm := (readoutJet_regular P n (hF.smooth n ())).2 l c
    rw [← hp.map_eq, integral_map hp.measurable.aemeasurable hm.aestronglyMeasurable]
    exact integral_congr_ae (ae_of_all _ (readoutJet_readDraw P l c))
  have hmean (n : ℕ) : ContDiff ℝ ∞ (readoutMean P E f n) ∧
      ∀ l c, scalarPartial l (readoutMean P E f n) c =
        ∫ W, scalarPartial l (fun u => P.encoded.avg f u n W) c ∂μ n := by
    letI : ∀ e, IsProbabilityMeasure (encodedEntry E V n e) := fun e => (hν n e).prob
    letI : IsProbabilityMeasure (μ n) := by
      change IsProbabilityMeasure (Measure.pi (encodedEntry E V n))
      infer_instance
    have hm (l : List (Fin d)) : ∃ (C : ℝ) (D : ℕ), ∀ c,
        Integrable (fun W => |scalarPartial l (fun u => P.encoded.avg f u n W) c|) (μ n) ∧
        ∫ W, |scalarPartial l (fun u => P.encoded.avg f u n W) c| ∂μ n ≤ C * (1 + ‖c‖) ^ D := by
      obtain ⟨C, D, hCD⟩ := hF.moments l 0 1
      refine ⟨C, D, fun c => ?_⟩
      have h := hCD n () c (encodedEntry E V n) (hν n) [] (by simp)
      simpa only [MomLe, spd, pow_one, μ] using h
    have hr : readoutMean P E f n = fun c => ∫ W, P.encoded.avg f c n W ∂μ n :=
      funext fun c => (htrans n [] c).symm
    rw [hr]
    exact integrated_jet_smooth (μ n) (hF.smooth n ()) hm
  refine ⟨fun n => (hmean n).1, fun n l c => ((hmean n).2 l c).trans (htrans n l c), ?_⟩
  choose C D hCD using fun a : Fin d => hF.moments [a] 0 1
  refine ⟨∑ a, max (C a) 0, ∑ a, D a, fun n c c' => ?_⟩
  let R := ‖c‖ + ‖c'‖
  have hd (y : Fin d → ℝ) (hy : y ∈ Metric.closedBall (0 : Fin d → ℝ) R) :
      ‖fderiv ℝ (readoutMean P E f n) y‖ ≤ (∑ a, max (C a) 0) * (1 + R) ^ (∑ a, D a) := by
    have hy' : ‖y‖ ≤ R := by simpa only [Metric.mem_closedBall, dist_zero_right] using hy
    refine (linear_norm_le_coord_sum _).trans ?_
    rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun a _ => ?_
    have hm : (∫ W, |scalarPartial [a] (fun u => P.encoded.avg f u n W) y| ∂μ n) ≤
        C a * (1 + ‖y‖) ^ D a := by
      have h := (hCD a n () y (encodedEntry E V n) (hν n) [] (by simp)).2
      simpa only [spd, pow_one, μ] using h
    have hD : D a ≤ ∑ j, D j :=
      Finset.single_le_sum (fun j _ => Nat.zero_le (D j)) (Finset.mem_univ a)
    change |scalarPartial [a] (readoutMean P E f n) y| ≤ _
    rw [(hmean n).2 [a] y]
    calc
      |∫ W, scalarPartial [a] (fun u => P.encoded.avg f u n W) y ∂μ n| ≤
          ∫ W, |scalarPartial [a] (fun u => P.encoded.avg f u n W) y| ∂μ n :=
        abs_integral_le_integral_abs
      _ ≤ C a * (1 + ‖y‖) ^ D a := hm
      _ ≤ max (C a) 0 * (1 + R) ^ (∑ j, D j) := by
        refine mul_le_mul (le_max_left _ _) ?_ (by positivity) (le_max_right _ _)
        exact (pow_le_pow_left₀ (by positivity) (add_le_add_left hy' 1) _).trans
          (pow_le_pow_right₀ (le_add_of_nonneg_right (add_nonneg (norm_nonneg c) (norm_nonneg c'))) hD)
  have hc : c ∈ Metric.closedBall (0 : Fin d → ℝ) R := by
    rw [Metric.mem_closedBall, dist_zero_right]
    exact le_add_of_nonneg_right (norm_nonneg c')
  have hc' : c' ∈ Metric.closedBall (0 : Fin d → ℝ) R := by
    rw [Metric.mem_closedBall, dist_zero_right]
    exact le_add_of_nonneg_left (norm_nonneg c)
  have h := (convex_closedBall (0 : Fin d → ℝ) R).norm_image_sub_le_of_norm_fderiv_le
    (fun y _ => ((hmean n).1.differentiable (by simp) y)) hd hc' hc
  simpa only [Real.norm_eq_abs, R, add_assoc] using h

/-- Scalar jets preserve differences of smooth functions. -/
private theorem scalarJet_sub {d : ℕ} (l : List (Fin d)) {F G : (Fin d → ℝ) → ℝ}
    (hF : ContDiff ℝ ∞ F) (hG : ContDiff ℝ ∞ G) :
    scalarPartial l (fun u => F u - G u) = fun u => scalarPartial l F u - scalarPartial l G u := by
  induction l generalizing F G with
  | nil => rfl
  | cons a l ih =>
    have hp : pdv (fun u => F u - G u) a = fun u => pdv F a u - pdv G a u := by
      funext u
      rw [pdv, fderiv_sub (hF.differentiable (by simp) u) (hG.differentiable (by simp) u)] <;> rfl
    simp only [scalarPartial, hp]
    exact ih (contDiff_scalarJet [a] hF) (contDiff_scalarJet [a] hG)

/-- Mixed scalar derivatives of the centered readout have Gaussian-order even moments. -/
theorem centered_scalar_jets (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (l : List (Fin d)) (k : ℕ) (hk : 0 < k) :
    ∃ (C : ℝ) (D : ℕ), ∀ n c,
      Integrable (fun x => |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k))
        (drawLaw E V n) ∧
      ∫ x, |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k)
        ∂drawLaw E V n ≤ C * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ k := by
  classical
  obtain ⟨m, hν⟩ := encodedEntry_inClass (V := V) E
  obtain ⟨hF, hD⟩ := readout_partials P.encoded hs hf m
  obtain ⟨C, D, hRep⟩ := replacement_moment (fun n c W => P.encoded.avg f c n W) hF hD l k
  obtain ⟨A, p, hMom⟩ := hF.moments l 0 (2 * k)
  let Q := max C 0 * (2 : ℝ) ^ (3 * k)
  let L := (2 * (k : ℝ) - 1) * (((M + 1) + V : ℕ) : ℝ)
  refine ⟨L ^ k * Q, D, fun n c => ?_⟩
  let ν := encodedEntry E V n
  let μ := prodLaw ν
  letI : ∀ e, IsProbabilityMeasure (ν e) := fun e => (hν n e).prob
  letI : IsProbabilityMeasure μ := by
    change IsProbabilityMeasure (Measure.pi ν)
    infer_instance
  let G (W : Idx ((M + 1) + V) n → ℝ) :=
    scalarPartial l (fun u => P.encoded.avg f u n W) c
  let H (x : PrimitiveDraw M V n) := scalarPartial l (fun u => P.avg f u x) c
  let z := ∫ W, G W ∂μ
  have hGc : Continuous G := (contDiff_scalarPartial l (hF.smooth n ())).continuous.comp
    (continuous_const.prodMk continuous_id)
  have hG : MomLe μ G (2 * k) (A * (1 + ‖c‖) ^ p) :=
    hMom n () c ν (hν n) [] (by simp)
  let B := Q * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ (3 * k)
  have hB : 0 ≤ B := by
    dsimp [B, Q]
    positivity
  have hR (e : Idx ((M + 1) + V) n) :
      ∫ x, |G x.1 - G (Function.update x.1 e x.2)| ^ (2 * k) ∂(μ.prod (ν e)) ≤ B := by
    have hn : 0 < n := Nat.zero_lt_of_lt e.2.1.isLt
    have hnR : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast (show 1 ≤ n from hn)
    have hpow : ((n : ℝ) + 1) ^ (3 * k) ≤ (2 * (n : ℝ)) ^ (3 * k) :=
      pow_le_pow_left₀ (by positivity) (by linarith) _
    calc
      (∫ x, |G x.1 - G (Function.update x.1 e x.2)| ^ (2 * k) ∂(μ.prod (ν e))) ≤
          C * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := hRep n hn ν (hν n) e c
      _ ≤ max C 0 * (1 + ‖c‖) ^ D / (n : ℝ) ^ (3 * k) := by
        exact div_le_div_of_nonneg_right
          (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity)) (by positivity)
      _ ≤ B := by
        apply (div_le_div_iff₀ (pow_pos hnR _) (by positivity)).2
        calc
          max C 0 * (1 + ‖c‖) ^ D * (((n : ℝ) + 1) ^ (3 * k)) ≤
              max C 0 * (1 + ‖c‖) ^ D * ((2 * (n : ℝ)) ^ (3 * k)) :=
            mul_le_mul_of_nonneg_left hpow (by positivity)
          _ = Q * (1 + ‖c‖) ^ D * (n : ℝ) ^ (3 * k) := by
            dsimp [Q]
            rw [mul_pow]
            ring
  have hfactor : 0 ≤ 2 * (k : ℝ) - 1 := by
    have hk1 : (1 : ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k from hk)
    linarith
  have hcard : (Fintype.card (Idx ((M + 1) + V) n) : ℝ) =
      (((M + 1) + V : ℕ) : ℝ) * (n : ℝ) ^ 2 := by
    simp only [Idx, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, pow_two]
  have hsize : (2 * (k : ℝ) - 1) * Fintype.card (Idx ((M + 1) + V) n) ≤
      L * ((n : ℝ) + 1) ^ 2 := by
    calc
      _ = L * (n : ℝ) ^ 2 := by
        rw [hcard]
        exact (mul_assoc _ _ _).symm
      _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _)
        (mul_nonneg hfactor (by positivity))
  have hrate : ∫ W, |G W - z| ^ (2 * k) ∂μ ≤ L ^ k * Q * (1 + ‖c‖) ^ D / ((n : ℝ) + 1) ^ k := by
    calc
      _ ≤ ((2 * (k : ℝ) - 1) * Fintype.card (Idx ((M + 1) + V) n)) ^ k * B :=
        centered_moment_of_replacements ν G hGc.measurable k hk hG.1 B hB hR
      _ ≤ (L * ((n : ℝ) + 1) ^ 2) ^ k * B :=
        mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (mul_nonneg hfactor (by positivity)) hsize _) hB
      _ = _ := by
        have hnz : (n : ℝ) + 1 ≠ 0 := by positivity
        dsimp only [B]
        rw [mul_pow, ← pow_mul, show 3 * k = 2 * k + k by omega, pow_add]
        field_simp [hnz] <;> ring
  have hZ : MomLe μ (fun _ => -z) (2 * k) (|-z| ^ (2 * k)) := by
    exact ⟨integrable_const _, by simp [integral_const, probReal_univ]⟩
  have hI : Integrable (fun W => |G W - z| ^ (2 * k)) μ := by
    simpa only [sub_eq_add_neg] using (MomLe.add hGc continuous_const hG hZ).1
  have hp := readDraw_preserving E V n
  have hprim := readoutJet_regular P n (hF.smooth n ())
  have hH : Measurable H := hprim.2 l c
  have hAgree (W : Idx ((M + 1) + V) n → ℝ) : G W = H (readDraw W) := readoutJet_readDraw P l c W
  obtain ⟨hmean, hcomm, _⟩ := mean_scalar_stability P E hs hf
  have hz : scalarPartial l (readoutMean P E f n) c = z := by
    rw [hcomm n l c]
    change (∫ x, H x ∂drawLaw E V n) = z
    rw [← hp.map_eq, integral_map hp.measurable.aemeasurable hH.aestronglyMeasurable]
    exact integral_congr_ae (ae_of_all _ fun W => (hAgree W).symm)
  have he : (fun x : PrimitiveDraw M V n =>
      |scalarPartial l (fun u => P.avg f u x - readoutMean P E f n u) c| ^ (2 * k)) =
        fun x => |H x - z| ^ (2 * k) := by
    funext x
    rw [scalarJet_sub l (hprim.1 x) (hmean n), hz]
  have hm : Measurable (fun x => |H x - z| ^ (2 * k)) := (hH.sub measurable_const).abs.pow_const _
  rw [he]
  refine ⟨(hp.integrable_comp hm.aestronglyMeasurable).1 ?_, ?_⟩
  · simpa only [Function.comp_apply, hAgree] using hI
  · rw [← hp.map_eq, integral_map hp.measurable.aemeasurable hm.aestronglyMeasurable]
    simpa only [← hAgree] using hrate

/-- One envelope controls the centered field at all scalar parameters, including draw-dependent ones. -/
theorem uniform_fluctuations (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f)
    (k : ℕ) (hk : 0 < k) :
    ∃ (D : ℕ) (C : ℝ) (Z : (n : ℕ) → PrimitiveDraw M V n → ℝ),
      (∀ n, Measurable (Z n)) ∧
      (∀ n, Integrable (fun x => |Z n x| ^ (2 * k)) (drawLaw E V n) ∧
        ∫ x, |Z n x| ^ (2 * k) ∂drawLaw E V n ≤ C / ((n : ℝ) + 1) ^ k) ∧
      ∀ n c x, |P.avg f c x - readoutMean P E f n c| ≤ |Z n x| * (1 + ‖c‖) ^ D := by
  sorry

/-- The smooth scalar bias changes by O(1/√n) in the Lindeberg swap [TP4b:lemma:dc_bound]. -/
theorem mean_gaussian_comparison (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∃ C : ℝ, ∀ n, 0 < n →
      |readoutMean P E f n c₀ - ∫ x, P.avg f c₀ x ∂primitiveLaw M V n| ≤ C / Real.sqrt n := by
  sorry

/-- The Gaussian scalar comparison gives the deterministic centering error at a frozen input [TP4b:1219-1239]. -/
theorem mean_ket_bias (hs : SmoothPrefix P.encoded K) (hf : PolySmooth f) (c₀ : Fin d → ℝ) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) *
      (readoutMean P E f n c₀ - P.encoded.ketAvg f c₀)) atTop (𝓝 0) := by
  sorry

end TensorEngine.Programs.OuterNG
