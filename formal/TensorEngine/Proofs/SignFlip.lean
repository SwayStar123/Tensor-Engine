/- Proofs of the SignFlip claims (`tensor_engine/claims/sign_flip.py`). -/
import Mathlib.Probability.Independence.Integration
import TensorEngine.Generated.SignFlip
import TensorEngine.OpsReal.Rope
import TensorEngine.Proofs.AdamPositions.Witness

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

theorem slice_flip_zero_cross_moment_identity_holds : slice_flip_zero_cross_moment_identity :=
  ⟨SignFlip.slice_flip, SignFlip.slice_flip_witness⟩

theorem slice_flip_zero_cross_moment_flip_zero_cross_moment_holds :
    slice_flip_zero_cross_moment_flip_zero_cross_moment :=
  slice_flip_zero_cross_moment_identity_holds.1

namespace SignFlip

lemma sq_flip {n : ℕ} (x : Fin n → ℝ) (S : Finset (Fin n)) (j : Fin n) :
    (if j ∈ S then -x j else x j) * (if j ∈ S then -x j else x j) = x j * x j := by
  split_ifs <;> ring

lemma meanSquare_flip {n : ℕ} (x : Fin n → ℝ) (S : Finset (Fin n)) :
    Ops.meanSquare n (fun j => if j ∈ S then -x j else x j) = Ops.meanSquare n x := by
  simp only [Ops.meanSquare, sq_flip]

lemma sumSq_flip {n : ℕ} (x : Fin n → ℝ) (S : Finset (Fin n)) :
    Ops.sumSq n (fun j => if j ∈ S then -x j else x j) = Ops.sumSq n x := by
  simp only [Ops.sumSq, sq_flip]

lemma meanSquare_perm {n : ℕ} (x : Fin n → ℝ) (σ : Equiv.Perm (Fin n)) :
    Ops.meanSquare n (fun j => x (σ j)) = Ops.meanSquare n x := by
  simp only [Ops.meanSquare, Ops.sumFin_eq_sum]
  rw [Equiv.sum_comp σ (fun j => x j * x j)]

lemma sumSq_perm {n : ℕ} (x : Fin n → ℝ) (σ : Equiv.Perm (Fin n)) :
    Ops.sumSq n (fun j => x (σ j)) = Ops.sumSq n x := by
  simp only [Ops.sumSq, Ops.sumFin_eq_sum]
  rw [Equiv.sum_comp σ (fun j => x j * x j)]

theorem rms_equivariant (n : ℕ) (eps c : ℝ) (g x : Fin n → ℝ) (S : Finset (Fin n)) (σ : Equiv.Perm (Fin n))
    (i : Fin n) :
    let x' := fun j => if j ∈ S then -x j else x j
    (Ops.rmsnorm eps x' i = if i ∈ S then -Ops.rmsnorm eps x i else Ops.rmsnorm eps x i) ∧
    (Ops.rmsnormGain eps g x' i = if i ∈ S then -Ops.rmsnormGain eps g x i else Ops.rmsnormGain eps g x i) ∧
    (Ops.rmsnorm eps (fun j => x (σ j)) i = Ops.rmsnorm eps x (σ i)) ∧
    (Ops.rmsnormGain eps (fun _ => c) (fun j => x (σ j)) i = Ops.rmsnormGain eps (fun _ => c) x (σ i)) := by
  intro x'
  refine ⟨?_, ?_, ?_, ?_⟩
  · by_cases h : i ∈ S <;> simp [x', h, Ops.rmsnorm, meanSquare_flip, neg_mul]
  · by_cases h : i ∈ S <;> simp [x', h, Ops.rmsnormGain, Ops.rmsnorm, meanSquare_flip, neg_mul]
  · simp only [Ops.rmsnorm, meanSquare_perm]
  · simp only [Ops.rmsnormGain, Ops.rmsnorm, meanSquare_perm]

theorem l2_equivariant (n : ℕ) (eps c : ℝ) (g x : Fin n → ℝ) (S : Finset (Fin n)) (σ : Equiv.Perm (Fin n))
    (i : Fin n) :
    let x' := fun j => if j ∈ S then -x j else x j
    (Ops.l2norm eps x' i = if i ∈ S then -Ops.l2norm eps x i else Ops.l2norm eps x i) ∧
    (Ops.l2normGain eps g x' i = if i ∈ S then -Ops.l2normGain eps g x i else Ops.l2normGain eps g x i) ∧
    (Ops.l2norm eps (fun j => x (σ j)) i = Ops.l2norm eps x (σ i)) ∧
    (Ops.l2normGain eps (fun _ => c) (fun j => x (σ j)) i = Ops.l2normGain eps (fun _ => c) x (σ i)) := by
  intro x'
  refine ⟨?_, ?_, ?_, ?_⟩
  · by_cases h : i ∈ S <;> simp [x', h, Ops.l2norm, sumSq_flip, neg_mul]
  · by_cases h : i ∈ S <;> simp [x', h, Ops.l2normGain, Ops.l2norm, sumSq_flip, neg_mul]
  · simp only [Ops.l2norm, sumSq_perm]
  · simp only [Ops.l2normGain, Ops.l2norm, sumSq_perm]

lemma measurable_sumSq {n : ℕ} : Measurable (fun x : Fin n → ℝ => ∑ j : Fin n, x j * x j) :=
  Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).mul (measurable_pi_apply j)

lemma measurable_rmsnorm {n : ℕ} (eps : ℝ) : Measurable (fun x : Fin n → ℝ => Ops.rmsnorm eps x) := by
  refine measurable_pi_iff.mpr fun i => ?_
  have e : (fun x : Fin n → ℝ => Ops.rmsnorm eps x i)
      = fun x => x i * (1 / Real.sqrt ((∑ j : Fin n, x j * x j) / (n : ℝ) + eps)) := by
    funext x
    simp only [Ops.rmsnorm, Ops.meanSquare, Ops.sumFin_eq_sum]
    rfl
  rw [e]
  exact (measurable_pi_apply i).mul (measurable_const.div
    (Real.continuous_sqrt.measurable.comp ((measurable_sumSq.div_const _).add_const eps)))

lemma measurable_l2norm {n : ℕ} (eps : ℝ) : Measurable (fun x : Fin n → ℝ => Ops.l2norm eps x) := by
  refine measurable_pi_iff.mpr fun i => ?_
  have e : (fun x : Fin n → ℝ => Ops.l2norm eps x i)
      = fun x => x i * (1 / Real.sqrt ((∑ j : Fin n, x j * x j) + eps)) := by
    funext x
    simp only [Ops.l2norm, Ops.sumSq, Ops.sumFin_eq_sum]
    rfl
  rw [e]
  exact (measurable_pi_apply i).mul (measurable_const.div
    (Real.continuous_sqrt.measurable.comp (measurable_sumSq.add_const eps)))

lemma measurable_gain {n : ℕ} {f : (Fin n → ℝ) → Fin n → ℝ} (hf : Measurable f) (c : ℝ) :
    Measurable (fun x => fun i => f x i * (fun _ : Fin n => c) i) :=
  measurable_pi_iff.mpr fun i => ((measurable_pi_apply i).comp hf).mul_const c

/-- A measurable map commuting with σ keeps a group's exchangeability under σ jointly with the rest z. -/
theorem exchangeable_map {Ω : Type*} [MeasureSpace Ω] {n m : ℕ} (f : (Fin n → ℝ) → Fin n → ℝ) (hf : Measurable f)
    (σ : Equiv.Perm (Fin n)) (hσ : ∀ x i, f (fun j => x (σ j)) i = f x (σ i)) (x : Ω → Fin n → ℝ)
    (z : Ω → Fin m → ℝ)
    (h : IdentDistrib (fun ω => (x ω, z ω)) (fun ω => (fun j => x ω (σ j), z ω)) volume volume) :
    IdentDistrib (fun ω => (f (x ω), z ω)) (fun ω => (fun j => f (x ω) (σ j), z ω)) volume volume := by
  have e : (fun ω => (fun j => f (x ω) (σ j), z ω)) = fun ω => (f (fun j => x ω (σ j)), z ω) := by
    funext ω
    refine Prod.ext ?_ rfl
    funext j
    exact (hσ (x ω) j).symm
  rw [e]
  exact h.comp (u := fun p : (Fin n → ℝ) × (Fin m → ℝ) => (f p.1, p.2))
    ((hf.comp measurable_fst).prodMk measurable_snd)

theorem rms_exchangeable {Ω : Type*} [MeasureSpace Ω] {n m : ℕ} (eps c : ℝ) (σ : Equiv.Perm (Fin n))
    (x : Ω → Fin n → ℝ) (z : Ω → Fin m → ℝ)
    (h : IdentDistrib (fun ω => (x ω, z ω)) (fun ω => (fun j => x ω (σ j), z ω)) volume volume) :
    IdentDistrib (fun ω => (Ops.rmsnorm eps (x ω), z ω))
      (fun ω => (fun j => Ops.rmsnorm eps (x ω) (σ j), z ω)) volume volume ∧
    IdentDistrib (fun ω => (Ops.rmsnormGain eps (fun _ => c) (x ω), z ω))
      (fun ω => (fun j => Ops.rmsnormGain eps (fun _ => c) (x ω) (σ j), z ω)) volume volume :=
  ⟨exchangeable_map _ (measurable_rmsnorm eps) σ (fun y i => (rms_equivariant n eps c 0 y ∅ σ i).2.2.1) x z h,
    exchangeable_map _ (measurable_gain (measurable_rmsnorm eps) c) σ
      (fun y i => (rms_equivariant n eps c 0 y ∅ σ i).2.2.2) x z h⟩

theorem l2_exchangeable {Ω : Type*} [MeasureSpace Ω] {n m : ℕ} (eps c : ℝ) (σ : Equiv.Perm (Fin n))
    (x : Ω → Fin n → ℝ) (z : Ω → Fin m → ℝ)
    (h : IdentDistrib (fun ω => (x ω, z ω)) (fun ω => (fun j => x ω (σ j), z ω)) volume volume) :
    IdentDistrib (fun ω => (Ops.l2norm eps (x ω), z ω))
      (fun ω => (fun j => Ops.l2norm eps (x ω) (σ j), z ω)) volume volume ∧
    IdentDistrib (fun ω => (Ops.l2normGain eps (fun _ => c) (x ω), z ω))
      (fun ω => (fun j => Ops.l2normGain eps (fun _ => c) (x ω) (σ j), z ω)) volume volume :=
  ⟨exchangeable_map _ (measurable_l2norm eps) σ (fun y i => (l2_equivariant n eps c 0 y ∅ σ i).2.2.1) x z h,
    exchangeable_map _ (measurable_gain (measurable_l2norm eps) c) σ
      (fun y i => (l2_equivariant n eps c 0 y ∅ σ i).2.2.2) x z h⟩

/-- x = (X, -X), X ~ N(0, 1): exchangeable under the swap, and not equal to its swap. -/
theorem exchangeable_witness :
    ∃ (Ω : Type) (_ : MeasureSpace Ω) (_ : IsProbabilityMeasure (volume : Measure Ω)) (x : Ω → Fin 2 → ℝ)
      (z : Ω → Fin 1 → ℝ),
      IdentDistrib (fun ω => (x ω, z ω)) (fun ω => (fun j => x ω (Equiv.swap 0 1 j), z ω)) volume volume ∧
      ∫ ω, (x ω 0 - x ω 1) ^ 2 = 4 := by
  have hX : HasLaw (noise 1 1 0 0) (gaussianReal 0 1) := (noise_stdNoise 1 1 0).law 0
  obtain ⟨-, -, hvar⟩ := gaussian_facts hX
  have hneg : IdentDistrib (noise 1 1 0 0) (fun ω => -noise 1 1 0 0 ω) volume volume :=
    ⟨hX.aemeasurable, hX.aemeasurable.neg, by
      rw [show (fun ω => -noise 1 1 0 0 ω) = (fun z : ℝ => -z) ∘ noise 1 1 0 0 from rfl,
        ← AEMeasurable.map_map_of_aemeasurable (by fun_prop) hX.aemeasurable, hX.map_eq, gaussianReal_map_neg,
        neg_zero]⟩
  have hv : Measurable (fun t : ℝ => ![t, -t]) :=
    measurable_pi_iff.mpr fun j => by fin_cases j <;> simp <;> fun_prop
  have hid := hneg.comp (u := fun t : ℝ => (![t, -t], (0 : Fin 1 → ℝ))) (hv.prodMk measurable_const)
  have e : (fun ω => (fun j => ![noise 1 1 0 0 ω, -noise 1 1 0 0 ω] (Equiv.swap 0 1 j), (0 : Fin 1 → ℝ)))
      = (fun t : ℝ => (![t, -t], (0 : Fin 1 → ℝ))) ∘ fun ω => -noise 1 1 0 0 ω := by
    funext ω
    refine Prod.ext ?_ rfl
    funext j
    fin_cases j <;> simp
  have sq : (fun ω => (![noise 1 1 0 0 ω, -noise 1 1 0 0 ω] 0 - ![noise 1 1 0 0 ω, -noise 1 1 0 0 ω] 1) ^ 2)
      = fun ω => 4 * noise 1 1 0 0 ω ^ 2 := by
    funext ω
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    ring
  refine ⟨NoiseSpace 1 1, inferInstance, inferInstance, fun ω => ![noise 1 1 0 0 ω, -noise 1 1 0 0 ω],
    fun _ => 0, ?_, ?_⟩
  · rw [e]
    exact hid
  · rw [sq, integral_const_mul, hvar]
    norm_num

end SignFlip

theorem norm_sign_equivariant_rms_sign_equivariant_holds : norm_sign_equivariant_rms_sign_equivariant :=
  ⟨SignFlip.rms_equivariant, SignFlip.rms_exchangeable⟩

theorem norm_sign_equivariant_l2_sign_equivariant_holds : norm_sign_equivariant_l2_sign_equivariant :=
  ⟨SignFlip.l2_equivariant, SignFlip.l2_exchangeable⟩

theorem norm_sign_equivariant_identity_holds : norm_sign_equivariant_identity :=
  ⟨norm_sign_equivariant_rms_sign_equivariant_holds, norm_sign_equivariant_l2_sign_equivariant_holds,
    SignFlip.exchangeable_witness⟩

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

namespace SignFlip

theorem rope_within {Ω : Type*} [MeasureSpace Ω] {h : ℕ} (X : Fin (h + h) → Ω → ℝ) (freq : Fin h → ℝ) (scale : ℝ)
    (inv : Bool) (t : ℕ) (i : Fin h)
    (hab : Integrable (fun ω => X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω))
    (ha : Integrable (fun ω => X (Fin.castAdd h i) ω ^ 2)) (hb : Integrable (fun ω => X (Fin.natAdd h i) ω ^ 2))
    (h0 : ∫ ω, X (Fin.castAdd h i) ω * X (Fin.natAdd h i) ω = 0)
    (hm : ∫ ω, X (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.natAdd h i) ω ^ 2) :
    let Y := fun j ω => Ops.ropeFreq freq scale inv t (fun k => X k ω) j
    ∫ ω, Y (Fin.castAdd h i) ω * Y (Fin.natAdd h i) ω = 0 ∧
      ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, Y (Fin.natAdd h i) ω ^ 2 ∧
      ∫ ω, Y (Fin.castAdd h i) ω ^ 2 = ∫ ω, X (Fin.castAdd h i) ω ^ 2 := by
  intro Y
  have w := within (fun ω => X (Fin.castAdd h i) ω) (fun ω => X (Fin.natAdd h i) ω)
    (Real.cos (Ops.ropeTurn freq scale inv t i)) (Real.sin (Ops.ropeTurn freq scale inv t i)) hab ha hb h0 hm
    (Real.cos_sq_add_sin_sq _)
  simp only [Y, Ops.ropeFreq_left, Ops.ropeFreq_right]
  refine ⟨Eq.trans (by congr 1; funext ω; ring) w.1,
    Eq.trans (Eq.trans (by congr 1; funext ω; ring) w.2.1) (by congr 1; funext ω; ring),
    Eq.trans (by congr 1; funext ω; ring) w.2.2⟩

theorem rope_cross {Ω : Type*} [MeasureSpace Ω] {h : ℕ} (X X' : Fin (h + h) → Ω → ℝ) (freq freq' : Fin h → ℝ)
    (scale scale' : ℝ) (inv inv' : Bool) (t t' : ℕ) (i i' : Fin h)
    (h1 : Integrable (fun ω => X (Fin.castAdd h i) ω * X' (Fin.castAdd h i') ω))
    (h2 : Integrable (fun ω => X (Fin.castAdd h i) ω * X' (Fin.natAdd h i') ω))
    (h3 : Integrable (fun ω => X (Fin.natAdd h i) ω * X' (Fin.castAdd h i') ω))
    (h4 : Integrable (fun ω => X (Fin.natAdd h i) ω * X' (Fin.natAdd h i') ω))
    (z1 : ∫ ω, X (Fin.castAdd h i) ω * X' (Fin.castAdd h i') ω = 0)
    (z2 : ∫ ω, X (Fin.castAdd h i) ω * X' (Fin.natAdd h i') ω = 0)
    (z3 : ∫ ω, X (Fin.natAdd h i) ω * X' (Fin.castAdd h i') ω = 0)
    (z4 : ∫ ω, X (Fin.natAdd h i) ω * X' (Fin.natAdd h i') ω = 0) :
    let Y := fun j ω => Ops.ropeFreq freq scale inv t (fun k => X k ω) j
    let Y' := fun j ω => Ops.ropeFreq freq' scale' inv' t' (fun k => X' k ω) j
    ∫ ω, Y (Fin.castAdd h i) ω * Y' (Fin.castAdd h i') ω = 0 ∧
    ∫ ω, Y (Fin.castAdd h i) ω * Y' (Fin.natAdd h i') ω = 0 ∧
    ∫ ω, Y (Fin.natAdd h i) ω * Y' (Fin.castAdd h i') ω = 0 ∧
    ∫ ω, Y (Fin.natAdd h i) ω * Y' (Fin.natAdd h i') ω = 0 := by
  intro Y Y'
  have w := cross (fun ω => X (Fin.castAdd h i) ω) (fun ω => X (Fin.natAdd h i) ω)
    (fun ω => X' (Fin.castAdd h i') ω) (fun ω => X' (Fin.natAdd h i') ω)
    (Real.cos (Ops.ropeTurn freq scale inv t i)) (Real.sin (Ops.ropeTurn freq scale inv t i))
    (Real.cos (Ops.ropeTurn freq' scale' inv' t' i')) (Real.sin (Ops.ropeTurn freq' scale' inv' t' i'))
    h1 h2 h3 h4 z1 z2 z3 z4
  simp only [Y, Y', Ops.ropeFreq_left, Ops.ropeFreq_right]
  exact ⟨Eq.trans (by congr 1; funext ω; ring) w.1, Eq.trans (by congr 1; funext ω; ring) w.2.1,
    Eq.trans (by congr 1; funext ω; ring) w.2.2.1, Eq.trans (by congr 1; funext ω; ring) w.2.2.2⟩

end SignFlip

theorem rope_pair_zero_cross_moment_identity_holds : rope_pair_zero_cross_moment_identity := by
  refine ⟨fun X freq scale inv t i => SignFlip.rope_within X freq scale inv t i,
    fun X X' freq freq' scale scale' inv inv' t t' i i' =>
      SignFlip.rope_cross X X' freq freq' scale scale' inv inv' t t' i i',
    fun a b c s hab ha hb h0 hm hcs => SignFlip.within a b c s hab ha hb h0 hm hcs,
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

universe u v w x

theorem rope_pair_zero_cross_moment_rotation_keeps_zero_cross_moments_holds :
    rope_pair_zero_cross_moment_rotation_keeps_zero_cross_moments.{u, v, w, x} :=
  let h := rope_pair_zero_cross_moment_identity_holds.{u, v, w, x}
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1⟩

end TensorEngine
