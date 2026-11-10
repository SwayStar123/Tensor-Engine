/- Proofs of the SignFlip claims (`tensor_engine/claims/sign_flip.py`). -/
import TensorEngine.Generated.SignFlip

namespace TensorEngine

open MeasureTheory ProbabilityTheory AdamPositions

namespace SignFlip

/-- A standard Gaussian has all moments, mean 0 and second moment 1. -/
lemma gaussian_facts {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {X : Ω → ℝ}
    (h : HasLaw X (gaussianReal 0 1)) :
    (∀ p : ℕ, MemLp X p) ∧ ∫ ω, X ω = 0 ∧ ∫ ω, X ω ^ 2 = 1 := by
  have hm : AEMeasurable X := h.aemeasurable
  have hL : ∀ p : ℕ, MemLp X p := fun p => by
    have := memLp_id_gaussianReal (μ := 0) (v := 1) p
    rw [← h.map_eq] at this
    simpa using (memLp_map_measure_iff aestronglyMeasurable_id hm).mp this
  have hmean : ∫ ω, X ω = 0 := by
    have := integral_map (μ := volume) hm (aestronglyMeasurable_id (μ := Measure.map X volume))
    rw [h.map_eq] at this
    simp only [id] at this
    rw [integral_id_gaussianReal] at this
    exact this.symm
  refine ⟨hL, hmean, ?_⟩
  rw [← variance_of_integral_eq_zero hm hmean]
  have := variance_map (μ := volume) (X := fun z : ℝ => z) (by fun_prop) hm
  rw [h.map_eq, variance_fun_id_gaussianReal] at this
  exact this.symm

/-- Independent standard Gaussians: the product is integrable with mean 0. -/
lemma indep_mul {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {U V : Ω → ℝ}
    (hU : HasLaw U (gaussianReal 0 1)) (hV : HasLaw V (gaussianReal 0 1)) (hind : IndepFun U V) :
    Integrable (fun ω => U ω * V ω) ∧ ∫ ω, U ω * V ω = 0 := by
  have h1 : Integrable U := (memLp_one_iff_integrable.mp (by simpa using (gaussian_facts hU).1 1))
  have h2 : Integrable V := (memLp_one_iff_integrable.mp (by simpa using (gaussian_facts hV).1 1))
  refine ⟨hind.integrable_mul h1 h2, ?_⟩
  have := hind.integral_mul_eq_mul_integral h1.aestronglyMeasurable h2.aestronglyMeasurable
  simp only [Pi.mul_apply] at this
  rw [this, (gaussian_facts hU).2.1, zero_mul]

theorem slice_flip {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (X Y : Ω → ℝ)
    (h : IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume)
    (_ : Integrable (fun ω => X ω * Y ω)) : ∫ ω, X ω * Y ω = 0 := by
  have := (h.comp (u := fun p : ℝ × ℝ => p.1 * p.2) (by fun_prop)).integral_eq
  simp only [Function.comp_def, neg_mul, integral_neg] at this
  linarith

theorem slice_flip_witness :
    ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (X Y : Ω → ℝ),
      IdentDistrib (fun ω => (X ω, Y ω)) (fun ω => (-X ω, Y ω)) volume volume ∧
      Integrable (fun ω => X ω * Y ω) ∧ ∫ ω, X ω ^ 2 = 1 ∧ ∫ ω, Y ω = 1 ∧ Y = fun ω => X ω ^ 2 := by
  have hX : HasLaw (noise 1 1 0 0) (gaussianReal 0 1) := (noise_stdNoise 1 1 0).law 0
  obtain ⟨hL, -, hvar⟩ := gaussian_facts hX
  have hneg : IdentDistrib (noise 1 1 0 0) (fun ω => -noise 1 1 0 0 ω) volume volume :=
    ⟨hX.aemeasurable, hX.aemeasurable.neg, by
      rw [show (fun ω => -noise 1 1 0 0 ω) = (fun z : ℝ => -z) ∘ noise 1 1 0 0 from rfl,
        ← AEMeasurable.map_map_of_aemeasurable (by fun_prop) hX.aemeasurable, hX.map_eq, gaussianReal_map_neg,
        neg_zero]⟩
  have hid : IdentDistrib (fun ω => (noise 1 1 0 0 ω, noise 1 1 0 0 ω ^ 2))
      (fun ω => (-noise 1 1 0 0 ω, noise 1 1 0 0 ω ^ 2)) volume volume :=
    by
      have e : (fun ω => (-noise 1 1 0 0 ω, noise 1 1 0 0 ω ^ 2)) = fun ω => (-noise 1 1 0 0 ω, (-noise 1 1 0 0 ω) ^ 2) := by
        funext ω; rw [neg_sq]
      rw [e]
      exact hneg.comp (u := fun x : ℝ => (x, x ^ 2)) (by fun_prop)
  have hint : Integrable (fun ω => noise 1 1 0 0 ω ^ 3) :=
    ((hL 3).integrable_norm_pow (by norm_num)).mono' ((hL 3).aestronglyMeasurable.pow 3)
      (ae_of_all _ fun ω => by simp [norm_pow])
  refine ⟨NoiseSpace 1 1, inferInstance, inferInstance, noise 1 1 0 0, fun ω => noise 1 1 0 0 ω ^ 2, hid, ?_,
    hvar, hvar, rfl⟩
  simpa [pow_succ, mul_comm, mul_left_comm, mul_assoc] using hint

end SignFlip

theorem slice_flip_uncorrelated_identity_holds : slice_flip_uncorrelated_identity :=
  ⟨SignFlip.slice_flip, SignFlip.slice_flip_witness⟩

namespace SignFlip

lemma meanSquare_update {n : ℕ} (x : Fin n → ℝ) (e : Fin n) :
    Ops.meanSquare n (Function.update x e (-x e)) = Ops.meanSquare n x := by
  have : ∀ j, Function.update x e (-x e) j * Function.update x e (-x e) j = x j * x j := fun j => by
    by_cases h : j = e <;> simp [h]
  simp only [Ops.meanSquare, this]

lemma sumSq_update {n : ℕ} (x : Fin n → ℝ) (e : Fin n) :
    Ops.sumSq n (Function.update x e (-x e)) = Ops.sumSq n x := by
  have : ∀ j, Function.update x e (-x e) j * Function.update x e (-x e) j = x j * x j := fun j => by
    by_cases h : j = e <;> simp [h]
  simp only [Ops.sumSq, this]

theorem norm_odd (n : ℕ) (eps : ℝ) (g x : Fin n → ℝ) (e i : Fin n) :
    let x' := Function.update x e (-x e)
    (Ops.rmsnorm eps x' i = if i = e then -Ops.rmsnorm eps x i else Ops.rmsnorm eps x i) ∧
    (Ops.rmsnormGain eps g x' i = if i = e then -Ops.rmsnormGain eps g x i else Ops.rmsnormGain eps g x i) ∧
    (Ops.l2norm eps x' i = if i = e then -Ops.l2norm eps x i else Ops.l2norm eps x i) ∧
    (Ops.l2normGain eps g x' i = if i = e then -Ops.l2normGain eps g x i else Ops.l2normGain eps g x i) := by
  intro x'
  by_cases h : i = e
  · subst h
    simp [x', Ops.rmsnormGain, Ops.l2normGain, Ops.rmsnorm, Ops.l2norm, meanSquare_update, sumSq_update]
  · simp [x', h, Ops.rmsnormGain, Ops.l2normGain, Ops.rmsnorm, Ops.l2norm, meanSquare_update, sumSq_update]

end SignFlip

theorem norm_odd_in_entry_identity_holds : norm_odd_in_entry_identity :=
  fun n eps g x e i => SignFlip.norm_odd n eps g x e i

namespace SignFlip

variable {Ω : Type*} [MeasureSpace Ω]

lemma lin3 {f g h : Ω → ℝ} (hf : Integrable f) (hg : Integrable g) (hh : Integrable h) (x y z : ℝ) :
    ∫ ω, (x * f ω + y * g ω + z * h ω) = x * (∫ ω, f ω) + y * (∫ ω, g ω) + z * ∫ ω, h ω := by
  have i1 : Integrable (fun ω => x * f ω) := hf.const_mul x
  have i2 : Integrable (fun ω => y * g ω) := hg.const_mul y
  have i3 : Integrable (fun ω => z * h ω) := hh.const_mul z
  have i12 : Integrable (fun ω => x * f ω + y * g ω) := i1.add i2
  simp only [integral_add i12 i3, integral_add i1 i2, integral_const_mul]

lemma lin4 {f g h k : Ω → ℝ} (hf : Integrable f) (hg : Integrable g) (hh : Integrable h) (hk : Integrable k)
    (x y z w : ℝ) :
    ∫ ω, (x * f ω + y * g ω + z * h ω + w * k ω)
      = x * (∫ ω, f ω) + y * (∫ ω, g ω) + z * (∫ ω, h ω) + w * ∫ ω, k ω := by
  have i1 : Integrable (fun ω => x * f ω + y * g ω + z * h ω) :=
    ((hf.const_mul x).add (hg.const_mul y)).add (hh.const_mul z)
  simp only [integral_add i1 (hk.const_mul w), lin3 hf hg hh, integral_const_mul]

theorem within (a b : Ω → ℝ) (c s : ℝ) (hab : Integrable (fun ω => a ω * b ω))
    (ha : Integrable (fun ω => a ω ^ 2)) (hb : Integrable (fun ω => b ω ^ 2))
    (h0 : (∫ ω, a ω * b ω) = 0) (hm : (∫ ω, a ω ^ 2) = (∫ ω, b ω ^ 2)) (hcs : c ^ 2 + s ^ 2 = 1) :
    ∫ ω, (c * a ω - s * b ω) * (s * a ω + c * b ω) = 0 ∧
      ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, (s * a ω + c * b ω) ^ 2 ∧
      ∫ ω, (c * a ω - s * b ω) ^ 2 = ∫ ω, a ω ^ 2 := by
  have e1 : ∫ ω, (c * a ω - s * b ω) * (s * a ω + c * b ω)
      = c * s * (∫ ω, a ω ^ 2) + (c ^ 2 - s ^ 2) * (∫ ω, a ω * b ω) + -(c * s) * ∫ ω, b ω ^ 2 := by
    refine Eq.trans ?_ (lin3 ha hab hb (c * s) (c ^ 2 - s ^ 2) (-(c * s)))
    congr 1; funext ω; ring
  have e2 : ∫ ω, (c * a ω - s * b ω) ^ 2
      = c ^ 2 * (∫ ω, a ω ^ 2) + -(2 * c * s) * (∫ ω, a ω * b ω) + s ^ 2 * ∫ ω, b ω ^ 2 := by
    refine Eq.trans ?_ (lin3 ha hab hb (c ^ 2) (-(2 * c * s)) (s ^ 2))
    congr 1; funext ω; ring
  have e3 : ∫ ω, (s * a ω + c * b ω) ^ 2
      = s ^ 2 * (∫ ω, a ω ^ 2) + (2 * c * s) * (∫ ω, a ω * b ω) + c ^ 2 * ∫ ω, b ω ^ 2 := by
    refine Eq.trans ?_ (lin3 ha hab hb (s ^ 2) (2 * c * s) (c ^ 2))
    congr 1; funext ω; ring
  rw [h0] at e1 e2 e3
  rw [← hm] at e1 e2 e3
  refine ⟨by rw [e1]; ring, by rw [e2, e3]; ring, ?_⟩
  rw [e2]
  linear_combination (∫ ω, a ω ^ 2) * hcs

theorem cross (a b a' b' : Ω → ℝ) (c s c' s' : ℝ)
    (h1 : Integrable (fun ω => a ω * a' ω)) (h2 : Integrable (fun ω => a ω * b' ω))
    (h3 : Integrable (fun ω => b ω * a' ω)) (h4 : Integrable (fun ω => b ω * b' ω))
    (z1 : ∫ ω, a ω * a' ω = 0) (z2 : ∫ ω, a ω * b' ω = 0) (z3 : ∫ ω, b ω * a' ω = 0)
    (z4 : ∫ ω, b ω * b' ω = 0) :
    ∫ ω, (c * a ω - s * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
    ∫ ω, (c * a ω - s * b ω) * (s' * a' ω + c' * b' ω) = 0 ∧
    ∫ ω, (s * a ω + c * b ω) * (c' * a' ω - s' * b' ω) = 0 ∧
    ∫ ω, (s * a ω + c * b ω) * (s' * a' ω + c' * b' ω) = 0 := by
  have key : ∀ x y z w : ℝ, ∫ ω, (x * (a ω * a' ω) + y * (a ω * b' ω) + z * (b ω * a' ω) + w * (b ω * b' ω)) = 0 :=
    fun x y z w => by rw [lin4 h1 h2 h3 h4]; simp only [z1, z2, z3, z4]; ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [← key (c * c') (-(c * s')) (-(s * c')) (s * s')]; congr 1; funext ω; ring
  · rw [← key (c * s') (c * c') (-(s * s')) (-(s * c'))]; congr 1; funext ω; ring
  · rw [← key (s * c') (-(s * s')) (c * c') (-(c * s'))]; congr 1; funext ω; ring
  · rw [← key (s * s') (s * c') (c * s') (c * c')]; congr 1; funext ω; ring

end SignFlip

theorem rope_pair_uncorrelated_identity_holds : rope_pair_uncorrelated_identity := by
  refine ⟨fun a b c s hab ha hb h0 hm hcs => SignFlip.within a b c s hab ha hb h0 hm hcs,
    fun a b a' b' c s c' s' => SignFlip.cross a b a' b' c s c' s', ?_⟩
  have hN : ∀ (j l : Fin 2), HasLaw (noise 2 2 j l) (gaussianReal 0 1) := fun j l => (noise_stdNoise 2 2 j).law l
  have hI : ∀ {j l j' l' : Fin 2}, (j, l) ≠ (j', l') → IndepFun (noise 2 2 j l) (noise 2 2 j' l') :=
    fun h => (noise_flat 2 2).indepFun h
  have m00 := SignFlip.indep_mul (hN 0 0) (hN 0 1) (hI (by decide))
  have m02 := SignFlip.indep_mul (hN 0 0) (hN 1 0) (hI (by decide))
  have m03 := SignFlip.indep_mul (hN 0 0) (hN 1 1) (hI (by decide))
  have m12 := SignFlip.indep_mul (hN 0 1) (hN 1 0) (hI (by decide))
  have m13 := SignFlip.indep_mul (hN 0 1) (hN 1 1) (hI (by decide))
  obtain ⟨hL0, -, hv0⟩ := SignFlip.gaussian_facts (hN 0 0)
  obtain ⟨hL1, -, hv1⟩ := SignFlip.gaussian_facts (hN 0 1)
  have sq : ∀ {X : NoiseSpace 2 2 → ℝ}, (∀ p : ℕ, MemLp X p) → Integrable (fun ω => X ω ^ 2) :=
    fun hL => MemLp.integrable_sq (by simpa using hL 2)
  exact ⟨NoiseSpace 2 2, inferInstance, inferInstance, noise 2 2 0 0, noise 2 2 0 1, noise 2 2 1 0, noise 2 2 1 1,
    m00.1, sq hL0, sq hL1, m00.2, by rw [hv0, hv1], hv0, m02.1, m03.1, m12.1, m13.1, m02.2, m03.2, m12.2, m13.2⟩

end TensorEngine
