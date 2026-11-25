import TensorEngine.Proofs.TPCor.NTK.Gradient
import TensorEngine.Proofs.TPCor.NTK.MLPTrace

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs

variable {L d b : ℕ}
variable {φ Dφ : ℝ → ℝ} (h : Activation φ Dφ) (x : Fin b → Fin d → ℝ)
  {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
  (w : ∀ n, Ω → Param L d n → ℝ) (hm : ∀ n, Measurable (w n))
  (hlaw : ∀ n, ν.map (w n) = stdG (Param L d n))

include h in
/-- Recover scalar continuity from the one-coordinate pseudo-Lipschitz bound. -/
private theorem activation_continuous : Continuous φ := by
  obtain ⟨C, p, hp⟩ := h.regular
  exact hp.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)

/-- Fixed-layer matrix slots are Borel reads. -/
private theorem weight_measurable {n : ℕ} (s : ℕ) (a c : Fin n) :
    Measurable (fun u : Param L d n → ℝ => weight u s a c) := by
  by_cases hs : s < L
  · simpa only [weight, dif_pos hs] using
      (measurable_pi_apply (.inr (.inl (⟨s, hs⟩, a, c)) : Param L d n))
  · simp only [weight, dif_neg hs]
    exact measurable_const

include h in
/-- Executed preactivations are Borel functions of the raw parameters. -/
private theorem pre_measurable {n : ℕ} (ξ : Fin d → ℝ) (s : ℕ) (a : Fin n) :
    Measurable (fun u : Param L d n → ℝ => pre φ u ξ s a) := by
  have hb (t : ℕ) (i : Fin n) : Measurable (fun u : Param L d n → ℝ => bias u t i) := by
    by_cases ht : t < L + 1
    · simpa only [bias, dif_pos ht] using
        (measurable_pi_apply (.inr (.inr (.inl (⟨t, ht⟩, i))) : Param L d n))
    · simp only [bias, dif_neg ht]
      exact measurable_const
  induction s generalizing a with
  | zero =>
    simp only [pre, Training.hid, Pi.add_apply, Ops.linear_apply]
    have hs : Measurable (fun u : Param L d n → ℝ => ∑ j, u (.inl (a, j)) * ξ j) :=
      by fun_prop
    exact (hs.mul_const _).add (hb 0 a)
  | succ s ih =>
    simp only [pre, Pi.add_apply, Ops.linear_apply]
    exact ((Finset.measurable_sum _ fun j _ =>
      (weight_measurable s a j).mul ((activation_continuous h).measurable.comp (ih j))).mul_const _).add
        (hb (s + 1) a)

/-- The current layer reads its own bias only through the final addition. -/
private theorem pre_change_bias {n : ℕ} (u v : Param L d n → ℝ) (ξ : Fin d → ℝ)
    (s : Fin (L + 1)) (a : Fin n)
    (agree : ∀ p ≠ (.inr (.inr (.inl (s, a))) : Param L d n), u p = v p) :
    pre φ u ξ s a =
      pre φ v ξ s a - v (.inr (.inr (.inl (s, a)))) + u (.inr (.inr (.inl (s, a)))) := by
  have he (i : Fin n) (j : Fin d) : u (.inl (i, j)) = v (.inl (i, j)) :=
    agree _ (by simp)
  have hw (t : ℕ) : weight u t = weight v t := by
    funext i j
    by_cases ht : t < L
    · simp only [weight, dif_pos ht]
      exact agree _ (by simp)
    · simp only [weight, dif_neg ht]
  have hb (t : ℕ) (ht : t < s) : bias u t = bias v t := by
    funext i
    simp only [bias, dif_pos (show t < L + 1 by omega)]
    refine agree _ fun heq => ?_
    have hp := Sum.inl.inj (Sum.inr.inj (Sum.inr.inj heq))
    exact (Nat.ne_of_lt ht) (congrArg (fun q : Fin (L + 1) × Fin n => q.1.val) hp)
  have hbefore (t : ℕ) (ht : t < s) : pre φ u ξ t = pre φ v ξ t := by
    induction t with
    | zero =>
      simp only [pre, hb 0 ht]
      rw [show (fun i j => u (.inl (i, j))) = (fun i j => v (.inl (i, j))) from
        funext fun i => funext (he i)]
    | succ t ih =>
      simp only [pre, hw t, ih (by omega), hb (t + 1) ht]
  have hcurrent (z : Param L d n → ℝ) : bias z s a = z (.inr (.inr (.inl (s, a)))) := by
    simp only [bias, dif_pos s.isLt, Fin.eta]
  have hbu := hcurrent u
  have hbv := hcurrent v
  cases hs : (s : ℕ) with
  | zero =>
    simp only [hs] at hbu hbv
    have he' := congrArg (fun A => Training.hid A ξ a) (funext fun i => funext (he i))
    simp only [hs, pre, Pi.add_apply, he', hbu, hbv]
    ring
  | succ t =>
    simp only [hs] at hbu hbv
    have ht : t < s := by omega
    simp only [hs, pre, Pi.add_apply, hw t, hbefore t ht, hbu, hbv]
    ring

include h in
/-- The fresh bias makes each physical preactivation avoid Lebesgue-null sets. -/
private theorem pre_derivative_ae {n : ℕ} (ξ : Fin d → ℝ) (s : Fin (L + 1)) (a : Fin n) :
    ∀ᵐ u ∂stdG (Param L d n), HasDerivAt φ (Dφ (pre φ u ξ s a)) (pre φ u ξ s a) := by
  classical
  obtain ⟨B, hsub, hB, hB0⟩ := exists_measurable_superset_of_null (ae_iff.mp h.derivative)
  let j : Param L d n := .inr (.inr (.inl (s, a)))
  let p : Param L d n → Prop := fun k => k ≠ j
  let e := MeasurableEquiv.piEquivPiSubtypeProd (fun _ : Param L d n => ℝ) p
  let j₀ : {k // ¬p k} := ⟨j, by simp [p]⟩
  have hmp := measurePreserving_piEquivPiSubtypeProd
    (fun _ : Param L d n => gaussianReal 0 1) p
  have hsec (v : Subtype p → ℝ) (q : {k // ¬p k} → ℝ) (k : Param L d n) :
      e.symm (v, q) k = if hk : p k then v ⟨k, hk⟩ else q ⟨k, hk⟩ :=
    Equiv.piEquivPiSubtypeProd_symm_apply ..
  have H : ∀ᵐ q ∂(stdG (Subtype p)).prod (stdG {k // ¬p k}),
      pre φ (e.symm q) ξ s a ∉ B := by
    apply (Measure.ae_prod_iff_ae_ae (((pre_measurable h ξ s a).comp e.symm.measurable) hB.compl)).2
    refine Filter.Eventually.of_forall fun v => ?_
    let c := pre φ (e.symm (v, 0)) ξ s a
    have hc (q : {k // ¬p k} → ℝ) : pre φ (e.symm (v, q)) ξ s a = c + q j₀ := by
      have hh := pre_change_bias (φ := φ) (e.symm (v, q)) (e.symm (v, 0)) ξ s a fun k hk => by
        simp only [hsec, dif_pos (show p k from hk)]
      have hj (q' : {k // ¬p k} → ℝ) : e.symm (v, q') j = q' j₀ := by
        rw [hsec, dif_neg j₀.2]
      change pre φ (e.symm (v, q)) ξ s a = c - e.symm (v, 0) j + e.symm (v, q) j at hh
      simpa only [hj, Pi.zero_apply, sub_zero] using hh
    have hshift : ∀ᵐ z ∂gaussianReal 0 1, c + z ∉ B := by
      have hvol : ∀ᵐ z ∂(volume : Measure ℝ), z ∉ B := (measure_eq_zero_iff_ae_notMem).1 hB0
      have hadd := measurePreserving_add_left (volume : Measure ℝ) c
      rw [← hadd.map_eq] at hvol
      exact (gaussianReal_absolutelyContinuous 0 one_ne_zero).ae_le
        (ae_of_ae_map hadd.measurable.aemeasurable hvol)
    have hmap : (stdG {k // ¬p k}).map (fun q => q j₀) = gaussianReal 0 1 :=
      (measurePreserving_eval (μ := fun _ : {k // ¬p k} => gaussianReal 0 1) j₀).map_eq
    rw [← hmap] at hshift
    exact (ae_of_ae_map (measurable_pi_apply j₀).aemeasurable hshift).mono
      fun q hq => by
        show pre φ (e.symm (v, q)) ξ s a ∉ B
        rwa [hc]
  have hmap : (stdG (Param L d n)).map e =
      (stdG (Subtype p)).prod (stdG {k // ¬p k}) := hmp.map_eq
  rw [← hmap] at H
  filter_upwards [ae_of_ae_map e.measurable.aemeasurable H] with u hu
  have hu' : pre φ u ξ s a ∉ B := by simpa only [e.symm_apply_apply] using hu
  by_contra hn
  exact hu' (hsub hn)

section FiniteDerivative

variable {n : ℕ}

local notation "Raw" => (Param L d n → ℝ)

/-- The direct change of a preactivation with the preceding activation held fixed. -/
private def preForcing (φ : ℝ → ℝ) (u z : Raw) (ξ : Fin d → ℝ) : ℕ → Fin n → ℝ
  | 0 => pre φ z ξ 0
  | s + 1 => Ops.linear (1 / Real.sqrt n) (weight z s) (fun j => φ (pre φ u ξ s j)) + bias z (s + 1)

/-- Differentiate the executed affine layer and its preceding activation. -/
private theorem pre_fderiv (u : Raw) (ξ : Fin d → ℝ)
    (hu : ∀ s ≤ L, ∀ a, HasDerivAt φ (Dφ (pre φ u ξ s a)) (pre φ u ξ s a))
    (s : ℕ) (hs : s ≤ L) (a : Fin n) :
    DifferentiableAt ℝ (fun v : Raw => pre φ v ξ s a) u ∧
    ∀ z : Raw, fderiv ℝ (fun v : Raw => pre φ v ξ s a) u z =
      match s with
      | 0 => preForcing φ u z ξ 0 a
      | t + 1 => preForcing φ u z ξ (t + 1) a +
          Ops.linear (1 / Real.sqrt n) (weight u t)
            (fun j => Dφ (pre φ u ξ t j) * fderiv ℝ (fun v : Raw => pre φ v ξ t j) u z) a := by
  let proj (p : Param L d n) : Raw →L[ℝ] ℝ := ContinuousLinearMap.proj p
  have hb (t : ℕ) (ht : t < L + 1) (i : Fin n) :
      HasFDerivAt (fun v : Raw => bias v t i) (proj (.inr (.inr (.inl (⟨t, ht⟩, i))))) u := by
    have e : (fun v : Raw => bias v t i) = fun v => v (.inr (.inr (.inl (⟨t, ht⟩, i)))) :=
      funext fun v => by simp only [bias, dif_pos ht]
    rw [e]
    exact (proj (.inr (.inr (.inl (⟨t, ht⟩, i))))).hasFDerivAt (x := u)
  induction s generalizing a with
  | zero =>
    have hs₀ := HasFDerivAt.fun_sum (u := Finset.univ) fun (j : Fin d) _ =>
      ((proj (.inl (a, j))).hasFDerivAt (x := u)).const_mul (ξ j)
    have hf : HasFDerivAt (fun v : Raw => pre φ v ξ 0 a)
        ((1 / Real.sqrt d) • (∑ j : Fin d, ξ j • proj (.inl (a, j))) +
          proj (.inr (.inr (.inl (⟨0, by omega⟩, a))))) u := by
      simpa only [proj, ContinuousLinearMap.proj_apply, Pi.add_def, pre, Training.hid,
        Pi.add_apply, Ops.linear_apply, mul_comm] using
        (hs₀.const_mul (1 / Real.sqrt d)).add (hb 0 (by omega) a)
    refine ⟨hf.differentiableAt, fun z => ?_⟩
    rw [hf.fderiv]
    simp only [proj, ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
      sum_apply, ContinuousLinearMap.proj_apply, smul_eq_mul,
      preForcing, pre, Training.hid, Pi.add_apply, Ops.linear_apply, bias, dif_pos (by omega : 0 < L + 1),
      mul_comm]
  | succ s ih =>
    have hlt : s < L := by omega
    have ha (j : Fin n) :=
      (hu s (by omega) j).comp_hasFDerivAt u (ih (by omega) j).1.hasFDerivAt
    have hw (j : Fin n) :
        HasFDerivAt (fun v : Raw => weight v s a j) (proj (.inr (.inl (⟨s, hlt⟩, a, j)))) u := by
      have e : (fun v : Raw => weight v s a j) = fun v => v (.inr (.inl (⟨s, hlt⟩, a, j))) :=
        funext fun v => by simp only [weight, dif_pos hlt]
      rw [e]
      exact (proj (.inr (.inl (⟨s, hlt⟩, a, j)))).hasFDerivAt (x := u)
    have hsum := HasFDerivAt.fun_sum (u := Finset.univ) fun (j : Fin n) _ => (hw j).fun_mul (ha j)
    have hf : HasFDerivAt (fun v : Raw => pre φ v ξ (s + 1) a)
        ((1 / Real.sqrt n) • (∑ j : Fin n,
          (weight u s a j • (Dφ (pre φ u ξ s j) • fderiv ℝ (fun v : Raw => pre φ v ξ s j) u) +
          φ (pre φ u ξ s j) • proj (.inr (.inl (⟨s, hlt⟩, a, j))))) +
          proj (.inr (.inr (.inl (⟨s + 1, by omega⟩, a))))) u := by
      simpa only [Pi.add_def, pre, Pi.add_apply, Ops.linear_apply, Function.comp_def, mul_comm] using
        (hsum.const_mul (1 / Real.sqrt n)).add (hb (s + 1) (by omega) a)
    refine ⟨hf.differentiableAt, fun z => ?_⟩
    rw [hf.fderiv]
    simp only [proj, ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
      sum_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, Function.comp_def,
      preForcing, Pi.add_apply, Ops.linear_apply, Finset.sum_add_distrib, bias,
      dif_pos (by omega : s + 1 < L + 1), weight, dif_pos hlt]
    have hcomm (j : Fin n) : φ (pre φ u ξ s j) * z (.inr (.inl (⟨s, hlt⟩, a, j))) =
        z (.inr (.inl (⟨s, hlt⟩, a, j))) * φ (pre φ u ξ s j) := mul_comm _ _
    simp_rw [hcomm]
    ring

/-- Move a pairing through the executed transpose. -/
private theorem dot_linear_transpose (k : ℝ) (W : Fin n → Fin n → ℝ) (a c : Fin n → ℝ) :
    (∑ i, a i * Ops.linear k W c i) = ∑ j, c j * Ops.linearT k W a j := by
  simp only [Ops.linear_apply, Ops.linearT_apply, ← mul_assoc, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Pairing with the reverse read reduces the derivative to the direct changes of earlier layers. -/
private theorem reverse_fderiv (u z : Raw) (ξ : Fin d → ℝ)
    (hu : ∀ s ≤ L, ∀ a, HasDerivAt φ (Dφ (pre φ u ξ s a)) (pre φ u ξ s a))
    (s : ℕ) (hs : s ≤ L) :
    (∑ a, delta φ Dφ u ξ (L - s) a * fderiv ℝ (fun v : Raw => pre φ v ξ s a) u z) =
      ∑ t : Fin (s + 1), ∑ a, delta φ Dφ u ξ (L - t) a * preForcing φ u z ξ t a := by
  induction s with
  | zero =>
    rw [Fin.sum_univ_one]
    exact Finset.sum_congr rfl fun a _ => congrArg (fun v => delta φ Dφ u ξ (L - 0) a * v)
      ((pre_fderiv u ξ hu 0 (by omega) a).2 z)
  | succ s ih =>
    have hsub : L - s = (L - (s + 1)) + 1 := by omega
    have hrev (j : Fin n) :
        delta φ Dφ u ξ (L - s) j =
          Dφ (pre φ u ξ s j) * Ops.linearT (1 / Real.sqrt n) (weight u s)
            (delta φ Dφ u ξ (L - (s + 1))) j := by
      rw [hsub, delta, ← hsub, show L - (L - s) = s by omega]
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc]
    rw [← ih (by omega)]
    have hd (a : Fin n) := (pre_fderiv u ξ hu (s + 1) hs a).2 z
    simp_rw [hd, mul_add, Finset.sum_add_distrib]
    rw [dot_linear_transpose]
    rw [add_comm]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by
      rw [hrev]
      ring

/-- Raw-parameter coefficients of the reverse pass. -/
def gradientSlot (φ Dφ : ℝ → ℝ) (u : Raw) (ξ : Fin d → ℝ) : Param L d n → ℝ
  | .inl (a, j) => (delta φ Dφ u ξ L a / Real.sqrt n) * (ξ j / Real.sqrt d)
  | .inr (.inl (s, a, j)) => (delta φ Dφ u ξ (L - (s + 1)) a / Real.sqrt n) *
      (φ (pre φ u ξ s j) / Real.sqrt n)
  | .inr (.inr (.inl (s, a))) => delta φ Dφ u ξ (L - s) a / Real.sqrt n
  | .inr (.inr (.inr a)) => φ (pre φ u ξ L a) / Real.sqrt n

/-- Expand the direct derivative of a matrix into its raw entries. -/
private theorem linear_slot_sum {m : ℕ} (a : Fin n → ℝ) (c : Fin m → ℝ) (W : Fin n → Fin m → ℝ) :
    (∑ i, a i * Ops.linear (1 / Real.sqrt m) W c i) / Real.sqrt n =
      ∑ i, ∑ j, (a i / Real.sqrt n * (c j / Real.sqrt m)) * W i j := by
  simp only [Ops.linear_apply, Finset.sum_div, ← mul_assoc, Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- Collect the input, hidden-weight and bias contributions to the derivative. -/
private theorem forcing_slots (u z : Raw) (ξ : Fin d → ℝ) :
    (∑ s : Fin (L + 1), ∑ a, delta φ Dφ u ξ (L - s) a * preForcing φ u z ξ s a) / Real.sqrt n =
      (∑ a, ∑ j, gradientSlot φ Dφ u ξ (.inl (a, j)) * z (.inl (a, j))) +
      (∑ s : Fin L, ∑ a, ∑ j,
        gradientSlot φ Dφ u ξ (.inr (.inl (s, a, j))) * z (.inr (.inl (s, a, j)))) +
      ∑ s : Fin (L + 1), ∑ a,
        gradientSlot φ Dφ u ξ (.inr (.inr (.inl (s, a)))) * z (.inr (.inr (.inl (s, a)))) := by
  let A : ℕ → Fin n → ℝ := fun
    | 0 => Training.hid (fun i j => z (.inl (i, j))) ξ
    | s + 1 => Ops.linear (1 / Real.sqrt n) (weight z s) (fun j => φ (pre φ u ξ s j))
  have hA (s : ℕ) (a : Fin n) : preForcing φ u z ξ s a = A s a + bias z s a := by
    cases s <;> rfl
  simp_rw [hA, mul_add, Finset.sum_add_distrib, add_div]
  congr 1
  · rw [Fin.sum_univ_succ, add_div]
    congr 1
    · simpa only [Fin.val_zero, Nat.sub_zero, A, Training.hid, gradientSlot] using
        (linear_slot_sum (delta φ Dφ u ξ L) ξ (fun i j => z (.inl (i, j))))
    · rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun s _ => ?_
      have hW : weight z s = fun i j => z (.inr (.inl (s, i, j))) := by
        funext i j
        simp only [weight, dif_pos s.isLt, Fin.eta]
      simpa only [Fin.val_succ, A, hW, gradientSlot] using
        (linear_slot_sum (delta φ Dφ u ξ (L - (s.val + 1))) (fun j => φ (pre φ u ξ s j))
          (fun i j => z (.inr (.inl (s, i, j)))))
  · simp only [Finset.sum_div]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun a _ => ?_
    simp only [bias, dif_pos s.isLt, Fin.eta, gradientSlot]
    ring

/-- The chain rule computes the gradient in the executed parameter coordinates. -/
private theorem output_coordinates (u : Raw) (ξ : Fin d → ℝ)
    (hu : ∀ s ≤ L, ∀ a, HasDerivAt φ (Dφ (pre φ u ξ s a)) (pre φ u ξ s a)) :
    DifferentiableAt ℝ (fun v : Raw => output φ v ξ) u ∧
      ∀ p, gradient (output φ) u ξ p = gradientSlot φ Dφ u ξ p := by
  classical
  let proj (a : Fin n) : Raw →L[ℝ] ℝ := ContinuousLinearMap.proj (.inr (.inr (.inr a)))
  have hr (a : Fin n) : HasFDerivAt (fun v : Raw => reader v a) (proj a) u :=
    (proj a).hasFDerivAt
  have ha (a : Fin n) := (hu L le_rfl a).comp_hasFDerivAt u (pre_fderiv u ξ hu L le_rfl a).1.hasFDerivAt
  have hsum := HasFDerivAt.fun_sum (u := Finset.univ) fun (a : Fin n) _ => (hr a).fun_mul (ha a)
  have hf : HasFDerivAt (fun v : Raw => output φ v ξ)
      ((1 / Real.sqrt n) • (∑ a : Fin n,
        (reader u a • (Dφ (pre φ u ξ L a) • fderiv ℝ (fun v : Raw => pre φ v ξ L a) u) +
          φ (pre φ u ξ L a) • proj a))) u := by
    simpa only [output, CLT.readout, div_eq_mul_inv, one_div, one_mul, mul_comm, Function.comp_def] using
      hsum.const_mul (1 / Real.sqrt n)
  have hdir (z : Raw) : fderiv ℝ (fun v : Raw => output φ v ξ) u z =
      ∑ p, gradientSlot φ Dφ u ξ p * z p := by
    have hread :
        fderiv ℝ (fun v : Raw => output φ v ξ) u z =
          ((∑ a, delta φ Dφ u ξ 0 a * fderiv ℝ (fun v : Raw => pre φ v ξ L a) u z) +
            ∑ a, φ (pre φ u ξ L a) * reader z a) / Real.sqrt n := by
      rw [hf.fderiv]
      simp only [ContinuousLinearMap.smul_apply, sum_apply, ContinuousLinearMap.add_apply,
        ContinuousLinearMap.proj_apply, smul_eq_mul, Function.comp_def, proj, reader, ← mul_assoc,
        delta, Finset.sum_add_distrib]
      ring
    have hrev := reverse_fderiv u z ξ hu L le_rfl
    rw [Nat.sub_self] at hrev
    rw [hread, hrev, add_div, forcing_slots]
    simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
    have hout :
        (∑ a, φ (pre φ u ξ L a) * reader z a) / Real.sqrt n =
          ∑ a, gradientSlot φ Dφ u ξ (.inr (.inr (.inr a))) * z (.inr (.inr (.inr a))) := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun a _ => by
        simp only [gradientSlot, reader]
        ring
    rw [hout]
    abel
  refine ⟨hf.differentiableAt, fun p => ?_⟩
  rw [gradient, hdir, Finset.sum_eq_single p]
  · simp
  · intro q _ hqp
    simp [Pi.single_eq_of_ne hqp]
  · exact fun hp => (hp (Finset.mem_univ p)).elim

/-- Two inverse square-root read scales produce the Gram normalization. -/
private theorem scaled_pair_sum {m : ℕ} (a a' : Fin m → ℝ) :
    (∑ i, (a i / Real.sqrt m) * (a' i / Real.sqrt m)) = (∑ i, a i * a' i) / (m : ℝ) := by
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [div_mul_div_comm, Real.mul_self_sqrt (by positivity : (0 : ℝ) ≤ m)]

/-- The Frobenius pairing of two raw matrix derivatives factors across the two axes. -/
private theorem outer_pair_sum {m : ℕ} (a a' : Fin n → ℝ) (c c' : Fin m → ℝ) :
    (∑ i, ∑ j, (a i / Real.sqrt n * (c j / Real.sqrt m)) * (a' i / Real.sqrt n * (c' j / Real.sqrt m))) =
      ((∑ i, a i * a' i) / (n : ℝ)) * ((∑ j, c j * c' j) / (m : ℝ)) := by
  rw [← scaled_pair_sum a a', ← scaled_pair_sum c c', Finset.sum_mul_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

end FiniteDerivative

include h in
/-- Fresh Gaussian biases make the executed chain rule valid simultaneously on a finite input set. -/
theorem gradient_coordinates_ae (n : ℕ) :
    ∀ᵐ u ∂stdG (Param L d n), ∀ i,
      HasCoordinates (fun v => output φ v (x i)) u (gradientSlot φ Dφ u (x i)) := by
  have hpre := ae_all_iff.2 fun i : Fin b => ae_all_iff.2 fun s : Fin (L + 1) =>
    ae_all_iff.2 fun a : Fin n => pre_derivative_ae h (x i) s a
  filter_upwards [hpre] with u hu
  have hg (i : Fin b) := output_coordinates u (x i)
    (fun s hs a => hu i ⟨s, by omega⟩ a)
  exact fun i => ⟨_, (hg i).1.hasFDerivAt, (hg i).2⟩

include h in
theorem gradient_gram_identity (n : ℕ) :
    ∀ᵐ u ∂stdG (Param L d n), (∀ i, DifferentiableAt ℝ (fun w => output φ w (x i)) u) ∧
      ∀ i j, tangentKernel (output φ) u (x i) (x j) =
      activationGram φ u x (L + 1) i j + ∑ s : Fin (L + 1),
        (activationGram φ u x s i j + 1) * deltaGram φ Dφ u x (L - s) i j := by
  filter_upwards [gradient_coordinates_ae (L := L) h x n] with u hu
  have hg (i : Fin b) : DifferentiableAt ℝ (fun v => output φ v (x i)) u ∧
      ∀ p, gradient (output φ) u (x i) p = gradientSlot φ Dφ u (x i) p :=
    ⟨(hu i).choose_spec.1.differentiableAt, fun p => (hu i).gradient_eq p⟩
  refine ⟨fun i => (hg i).1, fun i j => ?_⟩
  let g (i : Fin b) := gradientSlot φ Dφ u (x i)
  let A (s : ℕ) := activationGram φ u x s i j
  let D (r : ℕ) := deltaGram φ Dφ u x r i j
  have he : (∑ a, ∑ c, g i (.inl (a, c)) * g j (.inl (a, c))) = A 0 * D L := by
    rw [mul_comm (A 0)]
    exact outer_pair_sum (delta φ Dφ u (x i) L) (delta φ Dφ u (x j) L) (x i) (x j)
  have hw (s : Fin L) :
      (∑ a, ∑ c, g i (.inr (.inl (s, a, c))) * g j (.inr (.inl (s, a, c)))) =
        A (s + 1) * D (L - (s + 1)) := by
    rw [mul_comm (A (s + 1))]
    exact outer_pair_sum (delta φ Dφ u (x i) (L - (s + 1))) (delta φ Dφ u (x j) (L - (s + 1)))
      (fun a => φ (pre φ u (x i) s a)) (fun a => φ (pre φ u (x j) s a))
  have hb (s : Fin (L + 1)) :
      (∑ a, g i (.inr (.inr (.inl (s, a)))) * g j (.inr (.inr (.inl (s, a))))) = D (L - s) :=
    scaled_pair_sum (delta φ Dφ u (x i) (L - s)) (delta φ Dφ u (x j) (L - s))
  have hr : (∑ a, g i (.inr (.inr (.inr a))) * g j (.inr (.inr (.inr a)))) = A (L + 1) :=
    scaled_pair_sum (fun a => φ (pre φ u (x i) L a)) (fun a => φ (pre φ u (x j) L a))
  have hlayers : (∑ s : Fin (L + 1), A s * D (L - s)) =
      A 0 * D L + ∑ s : Fin L, A (s + 1) * D (L - (s + 1)) := by
    simpa only [Fin.val_zero, Nat.sub_zero, Fin.val_succ] using
      (Fin.sum_univ_succ (fun s : Fin (L + 1) => A s * D (L - s)))
  simp only [tangentKernel, (hg i).2, (hg j).2, Fintype.sum_sum_type, Fintype.sum_prod_type]
  change _ = A (L + 1) + ∑ s : Fin (L + 1), (A s + 1) * D (L - s)
  rw [he, hr]
  simp only [g] at hw hb
  simp_rw [hw, hb, add_mul, one_mul, Finset.sum_add_distrib]
  rw [hlayers]
  abel

include h in
/-- Transport the trace deviation rate to the MLP's physical Gaussian parameters. -/
private theorem trace_test_rate {f : (Fin (seeds L d + 2 * (L * b)) → ℝ) → ℝ} {c : ℝ}
    {X : ∀ n, (Param L d n → ℝ) → ℝ}
    (hf : Measurable f) (hf' : Programs.Measurable.PolyBounded f)
    (hc : (trace L x h).meanTest f = c) (hX : ∀ n, Measurable (X n))
    (he : ∀ (n : ℕ) (q : Programs.NoRank.Initial.Draw L (seeds L d) n),
      (∑ a, f ((trace L x h).row (2 * (L * b)) q a)) / (n : ℝ) = X n (unpack L q)) :
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param L d n)) X c := by
  let P := trace L x h
  let k := 2 * (L * b)
  have hg (t : ℕ) (_ : t < k) : Programs.Measurable.PolyBounded (P.φ t) :=
    (gate_regular L x h t).1.2
  have hrate := P.polynomial_test_rate hg hf hf'
  rw [P.regressionMean_eq hf (P.backprop_row_law hg (trace_backprop L x h)), hc] at hrate
  intro ε hε
  have hbad (n : ℕ) :
      stdG (Param L d n) {u | ε ≤ |X n u - c|} =
        IV.ivLaw L n P.μ P.S {q | ε ≤ |(∑ a, f (P.row k q a)) / (n : ℝ) - c|} := by
    have hset : MeasurableSet {u | ε ≤ |X n u - c|} :=
      measurableSet_le measurable_const ((hX n).sub_const c).abs
    have hu := (unpack_law (d := d) L n).measure_preimage hset.nullMeasurableSet
    exact hu.symm.trans (congrArg (IV.ivLaw L n P.μ P.S) (by
      ext q
      change (ε ≤ |X n (unpack L q) - c|) ↔ ε ≤ |(∑ a, f (P.row k q a)) / (n : ℝ) - c|
      rw [he n q]))
  simp only [hbad]
  exact hrate ε hε

include hm hlaw in
private theorem rate_ae {X : ∀ n, (Param L d n → ℝ) → ℝ} {c : ℝ}
    (H : Rate.CvI Rate.InvSqRate (fun n => stdG (Param L d n)) X c) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => X n (w n ω)) atTop (𝓝 c) :=
  ProgramsAS.ae_tendsto_of_summable
    (fun ε hε => Rate.invSq_summable (fun _ => prob_le_one) (H ε hε)) ν w hm hlaw

include h hm hlaw in
theorem activation_gram_ae (s : ℕ) (hs : s ≤ L + 1) (i j : Fin b) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => activationGram φ (w n ω) x s i j) atTop (𝓝 (cov φ x s i j)) := by
  cases s with
  | zero => exact Filter.Eventually.of_forall fun _ => tendsto_const_nhds
  | succ s =>
    have hs' : s ≤ L := by omega
    let k := 2 * (L * b)
    let f : (Fin (seeds L d + k) → ℝ) → ℝ := fun u =>
      activationRead L x φ s i u * activationRead L x φ s j u
    have hi := ((gate_regular L x h k).2 s hs' i).1
    have hj := ((gate_regular L x h k).2 s hs' j).1
    refine rate_ae ν w hm hlaw (X := fun n u => activationGram φ u x (s + 1) i j) ?_
    refine trace_test_rate h x (f := f) (X := fun n u => activationGram φ u x (s + 1) i j)
      (hi.1.mul hj.1) (hi.2.mul hj.2) (forward_pair_mean L x h s hs' i j) ?_ ?_
    · intro n
      change Measurable (fun u : Param L d n → ℝ =>
        (∑ a, φ (pre φ u (x i) s a) * φ (pre φ u (x j) s a)) / (n : ℝ))
      exact (Finset.measurable_sum _ fun a _ =>
        ((activation_continuous h).measurable.comp (pre_measurable h (x i) s a)).mul
          ((activation_continuous h).measurable.comp (pre_measurable h (x j) s a))).div_const _
    · intro n q
      change (∑ a, f ((trace L x h).row k q a)) / (n : ℝ) =
        (∑ a, φ (pre φ (unpack L q) (x i) s a) * φ (pre φ (unpack L q) (x j) s a)) / (n : ℝ)
      apply congrArg (fun z : ℝ => z / (n : ℝ))
      refine Finset.sum_congr rfl fun a _ => ?_
      dsimp only [f, activationRead]
      rw [(trace_execution L x h q s hs' i a).1, (trace_execution L x h q s hs' j a).1]

include h in
/-- The reverse read remains Borel for a discontinuous chosen derivative. -/
private theorem delta_measurable {n : ℕ} (ξ : Fin d → ℝ) (r : ℕ) (a : Fin n) :
    Measurable (fun u : Param L d n → ℝ => delta φ Dφ u ξ r a) := by
  induction r generalizing a with
  | zero =>
    simp only [delta, reader]
    exact (measurable_pi_apply _).mul (h.borel.comp (pre_measurable h ξ L a))
  | succ r ih =>
    simp only [delta, Ops.linearT_apply]
    exact (h.borel.comp (pre_measurable h ξ (L - (r + 1)) a)).mul
      ((Finset.measurable_sum _ fun i _ => (ih i).mul (weight_measurable (L - (r + 1)) i a)).mul_const _)

include h in
theorem adjoint_gram_rate (r : ℕ) (hr : r ≤ L) (i j : Fin b) :
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param L d n))
      (fun _ u => deltaGram φ Dφ u x r i j) (backwardCov φ Dφ x L r i j) := by
  let s := L - r
  have hs : s ≤ L := Nat.sub_le _ _
  have hrs : L - s = r := by
    dsimp [s]
    omega
  let k := 2 * (L * b)
  let f : (Fin (seeds L d + k) → ℝ) → ℝ := fun u =>
    adjointRead L x Dφ s i u * adjointRead L x Dφ s j u
  have hi := ((gate_regular L x h k).2 s hs i).2
  have hj := ((gate_regular L x h k).2 s hs j).2
  have hc : (trace L x h).meanTest f = backwardCov φ Dφ x L r i j := by
    rw [← hrs]
    exact backward_pair_mean L x h s hs i j
  refine trace_test_rate h x (f := f) (X := fun n u => deltaGram φ Dφ u x r i j)
    (hi.1.mul hj.1) (hi.2.mul hj.2) hc ?_ ?_
  · intro n
    change Measurable (fun u : Param L d n → ℝ =>
      (∑ a, delta φ Dφ u (x i) r a * delta φ Dφ u (x j) r a) / (n : ℝ))
    exact (Finset.measurable_sum _ fun a _ =>
      (delta_measurable h (x i) r a).mul (delta_measurable h (x j) r a)).div_const _
  · intro n q
    change (∑ a, f ((trace L x h).row k q a)) / (n : ℝ) =
      (∑ a, delta φ Dφ (unpack L q) (x i) r a * delta φ Dφ (unpack L q) (x j) r a) / (n : ℝ)
    apply congrArg (fun z : ℝ => z / (n : ℝ))
    refine Finset.sum_congr rfl fun a _ => ?_
    dsimp only [f]
    rw [(trace_execution L x h q s hs i a).2, (trace_execution L x h q s hs j a).2, hrs]

include h hm hlaw in
theorem adjoint_gram_ae (r : ℕ) (hr : r ≤ L) (i j : Fin b) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => deltaGram φ Dφ (w n ω) x r i j) atTop
      (𝓝 (backwardCov φ Dφ x L r i j)) :=
  rate_ae ν w hm hlaw (adjoint_gram_rate h x r hr i j)

include h hm hlaw in
/-- TP2 `eq:MLPNTKDecompLimit` [M:247-272], including the trained embedding, readout and every bias. -/
theorem mlp_ntk_at_init :
    ∀ᵐ ω ∂ν, ∀ i j, Tendsto (fun n => tangentKernel (output φ) (w n ω) (x i) (x j))
      atTop (𝓝 (kernel φ Dφ x L i j)) := by
  have hG : ∀ᵐ ω ∂ν, ∀ n, ∀ i j, tangentKernel (output φ) (w n ω) (x i) (x j) =
      activationGram φ (w n ω) x (L + 1) i j + ∑ s : Fin (L + 1),
        (activationGram φ (w n ω) x s i j + 1) * deltaGram φ Dφ (w n ω) x (L - s) i j := by
    apply ae_all_iff.2
    intro n
    have he := gradient_gram_identity (L := L) h x n
    rw [← hlaw n] at he
    exact ae_of_ae_map (hm n).aemeasurable (he.mono fun _ hu => hu.2)
  have hC := ae_all_iff.2 fun s : Fin (L + 2) => ae_all_iff.2 fun i : Fin b =>
    ae_all_iff.2 fun j : Fin b => activation_gram_ae h x ν w hm hlaw s (by omega) i j
  have hD := ae_all_iff.2 fun r : Fin (L + 1) => ae_all_iff.2 fun i : Fin b =>
    ae_all_iff.2 fun j : Fin b => adjoint_gram_ae h x ν w hm hlaw r (by omega) i j
  filter_upwards [hG, hC, hD] with ω hw hc hd
  intro i j
  simp_rw [hw]
  exact (hc (Fin.last (L + 1)) i j).add (tendsto_finsetSum _ fun s _ =>
    ((hc s.castSucc i j).add tendsto_const_nhds).mul (hd ⟨L - s, by omega⟩ i j))

end TensorEngine.TPCor.NTK.MLP
