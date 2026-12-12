import Mathlib.Analysis.SpecialFunctions.Artanh
import TensorEngine.Proofs.VardimRate.BorelTails.SharedBlocks

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

private abbrev Seed := ℕ → Fin 2 → ℝ
private abbrev Index := ℕ × Fin 2
private abbrev normal := gaussianReal 0 1

private def redraw (E : Seed) (p : Index) (x : ℝ) : Seed :=
  fun i j => Function.update (fun q : Index => E q.1 q.2) p x (i,j)

/-- Disintegrate one entry of the shared innovation stream. -/
private lemma ae_redraw (p : Index) (P : Seed → Prop) (hP : MeasurableSet {E | P E})
    (h : ∀ E, ∀ᵐ x ∂normal, P (redraw E p x)) : ∀ᵐ E ∂Forward.sharedLaw 2, P E := by
  let μ := Measure.infinitePi fun _ : Index => normal
  let F := fun w : (Index → ℝ) × ℝ => Function.update w.1 p w.2
  have hm : Measurable F := measurable_update'
  have hu : (μ.prod normal).map F = μ := by
    refine Measure.eq_infinitePi _ fun s t ht => ?_
    rw [Measure.map_apply hm (.pi s.countable_toSet fun i _ => ht i)]
    by_cases hp : p ∈ s
    · have he : F ⁻¹' Set.pi (s : Set Index) t =
          Set.pi (↑(s.erase p) : Set Index) t ×ˢ t p := by
        ext w
        simp only [Set.mem_preimage, Set.mem_pi, Set.mem_prod, Finset.mem_coe, Finset.mem_erase, F]
        constructor
        · intro hw
          exact ⟨fun i hi => by simpa [hi.1] using hw i hi.2, by simpa using hw p hp⟩
        · rintro ⟨hw, hx⟩ i hi
          by_cases he : i = p
          · simpa [he] using hx
          · simpa [he] using hw i ⟨he, hi⟩
      rw [he, Measure.prod_prod, Measure.infinitePi_pi _ (fun i _ => ht i),
        Finset.prod_erase_mul _ _ hp]
    · have he : F ⁻¹' Set.pi (s : Set Index) t = Set.pi (s : Set Index) t ×ˢ Set.univ := by
        ext w
        simp only [Set.mem_preimage, Set.mem_pi, Set.mem_prod, Finset.mem_coe, Set.mem_univ, and_true, F]
        exact forall_congr' fun i => forall_congr' fun hi => by
          rw [Function.update_of_ne (show i ≠ p from fun he => hp (he ▸ hi))]
      rw [he, Measure.prod_prod, measure_univ, mul_one, Measure.infinitePi_pi _ (fun i _ => ht i)]
  let G := MeasurableEquiv.curry ℕ (Fin 2) ℝ
  have hc : (μ.prod normal).map (G ∘ F) = Forward.sharedLaw 2 := by
    rw [← Measure.map_map G.measurable hm, hu]
    simpa only [Measure.infinitePi_eq_pi, G, μ, normal, Forward.sharedLaw, Programs.stdPi] using
      Measure.infinitePi_map_curry (fun (_ : ℕ) (_ : Fin 2) => normal)
  rw [← hc, ae_map_iff (G.measurable.comp hm).aemeasurable hP]
  apply (Measure.ae_prod_iff_ae_ae (p := fun w => P ((G ∘ F) w)) (hP.preimage (G.measurable.comp hm))).2
  exact ae_of_all _ fun E => h (G E)

private lemma ae_ne (x : ℝ) : ∀ᵐ y ∂normal, y ≠ x := by
  have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
  exact Measure.ae_ne _ _

private lemma scale_redraw (f : ℝ → ℝ) (n i : ℕ) (E : Seed) (x : ℝ) :
    sharedScale f n (redraw E (i,1) x) = sharedScale f n E := by
  simp [sharedScale, redraw, Function.update_of_ne]

private lemma cross_row (f : ℝ → ℝ) (hf : Measurable f) (n l i j : ℕ) (hij : i ≠ j) :
    ∀ᵐ E ∂Forward.sharedLaw 2, sharedScale f n E ≠ 0 →
      sharedScale f n E * E i 1 ≠ sharedScale f l E * E j 1 := by
  apply ae_redraw (i,1)
  · unfold sharedScale
    exact MeasurableSet.imp (measurableSet_eq_fun (by fun_prop) measurable_const).compl
      (measurableSet_eq_fun (by fun_prop) (by fun_prop)).compl
  intro E
  filter_upwards [ae_ne (sharedScale f l E * E j 1 / sharedScale f n E)] with x hx
  rw [scale_redraw, scale_redraw]
  simp only [redraw, Function.update_self, Function.update_of_ne
    (show (j,(1:Fin 2)) ≠ (i,1) from fun he => hij (congrArg Prod.fst he.symm))]
  exact fun h h' => hx ((eq_div_iff h).2 ((mul_comm _ _).trans h'))

private lemma scale_sq_diff (f : ℝ → ℝ) (n i : ℕ) (hi : i < n) (E : Seed) (x y : ℝ) :
    (n : ℝ) * (sharedScale f n (redraw E (i,0) x) ^ 2 -
      sharedScale f n (redraw E (i,0) y) ^ 2) = f x ^ 2 - f y ^ 2 := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (by omega)
  unfold sharedScale
  rw [Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity), ← sub_div, mul_div_cancel₀ _ hn,
    ← Finset.sum_sub_distrib, Finset.sum_eq_single (⟨i,hi⟩ : Fin n)]
  · simp [redraw]
  · intro j _ hj
    have hji : j.val ≠ i := fun h => hj (Fin.ext h)
    simp [redraw, hji]
  · simp

private lemma diff_width (f : ℝ → ℝ) (hf : Measurable f) (U : Set ℝ) (hU : MeasurableSet U)
    (hu : ∀ x ∈ U, ∀ y ∈ U, f x ^ 2 = f y ^ 2 → x = y ∨ x = -y)
    (n l i : ℕ) (hin : i < n) (hil : i < l) (hne : n ≠ l) :
    ∀ᵐ E ∂Forward.sharedLaw 2, E i 0 ∈ U → sharedScale f n E ≠ sharedScale f l E := by
  apply ae_redraw (i,0)
  · unfold sharedScale
    exact MeasurableSet.imp (hU.preimage (by fun_prop))
      (measurableSet_eq_fun (by fun_prop) (by fun_prop)).compl
  intro E
  let S := fun k x => sharedScale f k (redraw E (i,0) x)
  by_cases h : ∃ y ∈ U, S n y = S l y
  · obtain ⟨y, hy, he⟩ := h
    filter_upwards [ae_ne y, ae_ne (-y)] with x h₁ h₂ hx he'
    have hnx := scale_sq_diff f n i hin E x y
    have hlx := scale_sq_diff f l i hil E x y
    unfold S at he
    rw [he, he'] at hnx
    have hd := sub_eq_zero.2 (hnx.trans hlx.symm)
    rw [← sub_mul] at hd
    have hz := (mul_eq_zero.mp hd).resolve_left (sub_ne_zero.mpr (show (n : ℝ) ≠ l by exact_mod_cast hne))
    rw [hz, mul_zero] at hlx
    exact (hu x (by simpa [redraw] using hx) y hy (sub_eq_zero.mp hlx.symm)).elim h₁ h₂
  exact ae_of_all _ fun x hx he => h ⟨x, by simpa [redraw] using hx, he⟩

private lemma distinct_of_seed (f : ℝ → ℝ) (hf : Measurable f) (U : Set ℝ) (hU : MeasurableSet U)
    (hu : ∀ x ∈ U, ∀ y ∈ U, f x ^ 2 = f y ^ 2 → x = y ∨ x = -y)
    (hnz : ∀ x ∈ U, x ≠ 0 → f x ≠ 0) (m : ℕ) :
    ∀ᵐ E ∂Forward.sharedLaw 2, ∀ i < blockSize m, E i 0 ∈ U →
      Function.Injective (blockPoints f m E) := by
  have h0 : ∀ᵐ E ∂Forward.sharedLaw 2, ∀ i j, E i j ≠ 0 := by
    refine ae_all_iff.2 fun i => ae_all_iff.2 fun j => ae_redraw (i,j) _
      (measurableSet_eq_fun (by fun_prop) measurable_const).compl ?_
    intro E
    simpa [redraw] using ae_ne 0
  have h1 : ∀ᵐ E ∂Forward.sharedLaw 2, ∀ n l i j, i ≠ j → sharedScale f n E ≠ 0 →
      sharedScale f n E * E i 1 ≠ sharedScale f l E * E j 1 :=
    ae_all_iff.2 fun n => ae_all_iff.2 fun l => ae_all_iff.2 fun i => ae_all_iff.2 fun j =>
      ae_all_iff.2 fun h => cross_row f hf n l i j h
  have h2 : ∀ᵐ E ∂Forward.sharedLaw 2, ∀ n l i, i < n → i < l → n ≠ l →
      E i 0 ∈ U → sharedScale f n E ≠ sharedScale f l E :=
    ae_all_iff.2 fun n => ae_all_iff.2 fun l => ae_all_iff.2 fun i => ae_all_iff.2 fun hi =>
      ae_all_iff.2 fun hj => ae_all_iff.2 (diff_width f hf U hU hu n l i hi hj)
  filter_upwards [h0,h1,h2] with E hz hc hd i hi hE
  rintro ⟨a,j⟩ ⟨b,k⟩ he
  let n := blockSize m + a.val
  let l := blockSize m + b.val
  have hin : i < n := hi.trans_le (Nat.le_add_right _ _)
  have hil : i < l := hi.trans_le (Nat.le_add_right _ _)
  have hp : sharedScale f n E ≠ 0 := by
    apply ne_of_gt
    apply Real.sqrt_pos.2
    exact div_pos (Finset.sum_pos' (fun _ _ => sq_nonneg _)
      ⟨⟨i, hin⟩, Finset.mem_univ _, sq_pos_of_ne_zero (hnz _ hE (hz i 0))⟩)
      (Nat.cast_pos.2 (by omega))
  change sharedScale f n E * E j 1 = sharedScale f l E * E k 1 at he
  have hj : j = k := Fin.ext (Classical.byContradiction fun h => hc n l j k h hp he)
  subst k
  have hnl : n = l := Classical.byContradiction fun h => hd n l i hin hil h hE (mul_right_cancel₀ (hz j 1) he)
  exact Prod.ext (Fin.ext (Nat.add_left_cancel hnl)) rfl
/-- Tanh has atomless squared gate values, hence no collisions even within one row. -/
lemma tanh_block_distinct (m : ℕ) (hm : 2 ≤ m) :
    ∀ᵐ E ∂Forward.sharedLaw 2, Function.Injective (blockPoints tanhGate m E) := by
  have hpos : 0 < m := by omega
  have hn : 0 < blockSize m := Nat.ceil_pos.2 (by
      unfold markProb
      positivity)
  have ht (x : ℝ) : 0 < tanhGate x := by
    unfold tanhGate
    linarith [(abs_lt.1 (Real.abs_tanh_lt_one x)).1]
  have h := distinct_of_seed tanhGate (by
      unfold tanhGate
      fun_prop) Set.univ .univ
    (fun x _ y _ he => Or.inl (Real.tanh_injective (by
      have hh := (sq_eq_sq_iff_abs_eq_abs _ _).1 he
      rw [abs_of_pos (ht x), abs_of_pos (ht y)] at hh
      unfold tanhGate at hh
      linarith))) (fun x _ _ => (ht x).ne') m
  exact h.mono fun _ he => he 0 hn trivial

/-- Clipping allows an atom at one; exclude the all-saturated common prefix. -/
lemma clipped_block_distinct (m : ℕ) (_hm : 2 ≤ m) :
    Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints clippedGate m E)} ≤
      gaussianReal 0 1 {x | 1 ≤ |x|} ^ blockSize m := by
  let U := {x : ℝ | |x| < 1}
  have hu : MeasurableSet U := measurableSet_lt measurable_abs measurable_const
  have h := distinct_of_seed clippedGate (by
      unfold clippedGate
      fun_prop) U hu
    (fun x hx y hy he => by
      rw [clippedGate, clippedGate, min_eq_left (le_of_lt hx), min_eq_left (le_of_lt hy),
        sq_abs, sq_abs] at he
      exact sq_eq_sq_iff_eq_or_eq_neg.mp he)
    (fun x hx hn => by
        rw [clippedGate, min_eq_left (le_of_lt hx)]
        exact abs_ne_zero.2 hn) m
  let V := {x : Fin 2 → ℝ | 1 ≤ |x 0|}
  have hv : MeasurableSet V := measurableSet_le measurable_const (measurable_pi_apply 0).abs
  have hprob : Programs.stdPi 2 V = normal {x | 1 ≤ |x|} :=
    (measurePreserving_eval (fun _ : Fin 2 => normal) 0).measure_preimage
      (measurableSet_le measurable_const measurable_abs).nullMeasurableSet
  refine le_trans (b := Forward.sharedLaw 2 (Set.pi (↑(Finset.range (blockSize m)) : Set ℕ)
    (fun _ => V))) (measure_mono_ae ?_) ?_
  · filter_upwards [h] with E hE he i hi
    change 1 ≤ |E i 0|
    exact le_of_not_gt fun hlt => he (hE i (Finset.mem_range.mp hi) hlt)
  · rw [Forward.sharedLaw, Measure.infinitePi_pi _ (fun _ _ => hv)]
    simp [hprob, normal]

end TensorEngine.VardimReal.BorelTails
