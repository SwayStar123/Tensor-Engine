/- Exact second moment of a shared-matrix bilinear readout at init (gpt-6-pro p33 Theorem 3). With W the engine's iid
   init array (`Limits.weightLaw m n`, scaled by the executed `Ops.linear` factor 1/√n) and u, v ~ N(0, I_n) independent
   of it, F = (1/√m) Σ_i (Wu)_i (Wv)_i has E F = 0 and E F² = 1 + (m+1)/n (`shared_second_moment`), whereas two
   independent matrices give E F² = 1 (`fresh_second_moment`): the shared matrix adds the cross-row covariance 1/n
   of the products (Wu)_i (Wv)_i, which a fresh-reader (independent-particle) calculation misses. -/
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.ReadoutL2.FirstChaos

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.ReadoutL2

open Programs

/-- Every moment is finite: the class of polynomials in Gaussian coordinates is closed under + and ×. -/
def AllLp {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (f : Ω → ℝ) : Prop :=
  ∀ k : ℕ, MemLp f ((k + 1 : ℕ) : ENNReal) μ

section AllLp

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f g : Ω → ℝ}

lemma AllLp.add (hf : AllLp μ f) (hg : AllLp μ g) : AllLp μ (fun ω => f ω + g ω) := fun k => (hf k).add (hg k)

lemma AllLp.const_mul (c : ℝ) (hf : AllLp μ f) : AllLp μ (fun ω => c * f ω) := fun k => (hf k).const_mul c

lemma AllLp.mul (hf : AllLp μ f) (hg : AllLp μ g) : AllLp μ (fun ω => f ω * g ω) := by
  intro k
  have h : ENNReal.HolderTriple ((2 * k + 1 + 1 : ℕ) : ENNReal) ((2 * k + 1 + 1 : ℕ) : ENNReal)
      ((k + 1 : ℕ) : ENNReal) := by
    refine ⟨?_⟩
    rw [← two_mul, show 2 * k + 1 + 1 = 2 * (k + 1) by ring, Nat.cast_mul, Nat.cast_ofNat,
      ENNReal.mul_inv (Or.inl (by norm_num)) (Or.inl (by norm_num)), ← mul_assoc,
      ENNReal.mul_inv_cancel (by norm_num) (by norm_num), one_mul]
  exact (hf (2 * k + 1)).fun_mul (hg (2 * k + 1))

lemma AllLp.sum {ι : Type*} (s : Finset ι) {F : ι → Ω → ℝ} (h : ∀ i ∈ s, AllLp μ (F i)) :
    AllLp μ (fun ω => ∑ i ∈ s, F i ω) := fun k => memLp_finsetSum s fun i hi => h i hi k

lemma AllLp.const [IsFiniteMeasure μ] (c : ℝ) : AllLp μ (fun _ => c) := fun _ => memLp_const c

lemma AllLp.comp {Ω' : Type*} [MeasurableSpace Ω'] {ν : Measure Ω'} {T : Ω → Ω'}
    (hT : MeasurePreserving T μ ν) {f : Ω' → ℝ} (hf : AllLp ν f) : AllLp μ (fun ω => f (T ω)) :=
  fun k => (hf k).comp_measurePreserving hT

lemma AllLp.memLp_two (hf : AllLp μ f) : MemLp f 2 μ := by
  simpa using hf 1

lemma AllLp.integrable (hf : AllLp μ f) [IsFiniteMeasure μ] : Integrable f μ := by
  exact (by simpa using hf 0 : MemLp f 1 μ).integrable le_rfl

lemma AllLp.integrable_sq (hf : AllLp μ f) [IsFiniteMeasure μ] : Integrable (fun ω => f ω ^ 2) μ := by
  simpa [sq] using (hf.mul hf).integrable

end AllLp

lemma allLp_gaussian : AllLp (gaussianReal 0 1) (fun x : ℝ => x) := fun _ =>
  memLp_id_gaussianReal' (μ := 0) (v := 1) _ (ENNReal.natCast_ne_top _)


/-! ### Gaussian vector moments -/

lemma integral_aff_zero {k : ℕ} (z : Fin k → ℝ) : ∫ ξ, aff 0 z ξ ∂(stdPi k) = 0 := chaosB_aff 0 z

lemma integral_aff_sq {k : ℕ} (z : Fin k → ℝ) : ∫ ξ, aff 0 z ξ ^ 2 ∂(stdPi k) = ∑ j, z j ^ 2 := by
  have hb := chaosB_aff 0 z
  have ha : chaosA (aff 0 z) = z := funext (chaosA_aff 0 z)
  have hR : ∀ ξ, chaosR (aff 0 z) ξ = 0 := fun ξ => by simp [chaosR, hb, ha]
  have h := firstChaos_pythagoras (memLp_aff 0 z) 0 0
  simpa [hR, hb, ha, aff] using h

lemma allLp_coord {k : ℕ} (j : Fin k) : AllLp (stdPi k) (fun ξ : Fin k → ℝ => ξ j) :=
  allLp_gaussian.comp (measurePreserving_eval (fun _ : Fin k => gaussianReal 0 1) j)

variable {n : ℕ}

/-- The bilinear form Σ_ab M_ab u_a v_b. -/
def bil (M : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ := ∑ a, ∑ b, M a b * u a * v b

lemma bil_eq_aff (M : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    bil M u v = aff 0 (fun b => ∑ a, M a b * u a) v := by
  simp only [bil, aff, zero_add]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun b _ => by rw [Finset.sum_mul]

/-- The (u, v) pair of independent N(0, I_n) vectors. -/
abbrev uvLaw (n : ℕ) : Measure ((Fin n → ℝ) × (Fin n → ℝ)) := (stdPi n).prod (stdPi n)

lemma allLp_u (a : Fin n) : AllLp (uvLaw n) (fun x => x.1 a) :=
  (allLp_coord a).comp measurePreserving_fst

lemma allLp_v (a : Fin n) : AllLp (uvLaw n) (fun x => x.2 a) :=
  (allLp_coord a).comp measurePreserving_snd

lemma integral_bil_sq (M : Fin n → Fin n → ℝ) :
    ∫ x, bil M x.1 x.2 ^ 2 ∂(uvLaw n) = ∑ a, ∑ b, M a b ^ 2 := by
  have hint : Integrable (fun x => bil M x.1 x.2 ^ 2) (uvLaw n) := by
    refine AllLp.integrable_sq (AllLp.sum _ fun a _ => AllLp.sum _ fun b _ => ?_)
    exact ((AllLp.const (M a b)).mul (allLp_u a)).mul (allLp_v b)
  rw [integral_prod _ hint]
  simp_rw [bil_eq_aff, integral_aff_sq]
  have hz : ∀ b, Integrable (fun u : Fin n → ℝ => aff 0 (fun a => M a b) u ^ 2) (stdPi n) :=
    fun b => (memLp_aff 0 _).integrable_sq
  have hu : ∀ u : Fin n → ℝ, ∑ b, (∑ a, M a b * u a) ^ 2 = ∑ b, aff 0 (fun a => M a b) u ^ 2 :=
    fun u => Finset.sum_congr rfl fun b _ => by simp [aff]
  simp_rw [hu]
  rw [integral_finsetSum _ fun b _ => hz b, Finset.sum_comm]
  exact Finset.sum_congr rfl fun b _ => by simp_rw [integral_aff_sq]

lemma integral_bil (M : Fin n → Fin n → ℝ) : ∫ x, bil M x.1 x.2 ∂(uvLaw n) = 0 := by
  have hint : Integrable (fun x => bil M x.1 x.2) (uvLaw n) := by
    refine AllLp.integrable (AllLp.sum _ fun a _ => AllLp.sum _ fun b _ => ?_)
    exact ((AllLp.const (M a b)).mul (allLp_u a)).mul (allLp_v b)
  rw [integral_prod _ hint]
  simp_rw [bil_eq_aff, integral_aff_zero]
  simp

section Param

variable {Θ : Type*} [MeasurableSpace Θ] {ρ : Measure Θ} [IsProbabilityMeasure ρ]

/-- The bilinear form with a θ-dependent matrix, on the product law of (θ, (u, v)). -/
def bilS (M : Θ → Fin n → Fin n → ℝ) (ω : Θ × ((Fin n → ℝ) × (Fin n → ℝ))) : ℝ :=
  bil (M ω.1) ω.2.1 ω.2.2

lemma allLp_bilS {M : Θ → Fin n → Fin n → ℝ} (hM : ∀ a b, AllLp ρ fun θ => M θ a b) :
    AllLp (ρ.prod (uvLaw n)) (bilS M) := by
  unfold bilS bil
  refine AllLp.sum _ fun a _ => AllLp.sum _ fun b _ => ?_
  exact (((hM a b).comp measurePreserving_fst).mul ((allLp_u a).comp measurePreserving_snd)).mul
    ((allLp_v b).comp measurePreserving_snd)

/-- E (u^T M v)² = E Σ_ab M_ab² for u, v independent N(0, I) independent of a random matrix M. -/
lemma integral_bilS_sq {M : Θ → Fin n → Fin n → ℝ} (hM : ∀ a b, AllLp ρ fun θ => M θ a b) :
    ∫ ω, bilS M ω ^ 2 ∂(ρ.prod (uvLaw n)) = ∫ θ, ∑ a, ∑ b, M θ a b ^ 2 ∂ρ := by
  rw [integral_prod _ (allLp_bilS hM).integrable_sq]
  exact integral_congr_ae (Filter.Eventually.of_forall fun θ => integral_bil_sq (M θ))

lemma integral_bilS {M : Θ → Fin n → Fin n → ℝ} (hM : ∀ a b, AllLp ρ fun θ => M θ a b) :
    ∫ ω, bilS M ω ∂(ρ.prod (uvLaw n)) = 0 := by
  rw [integral_prod _ (allLp_bilS hM).integrable]
  simp only [bilS, integral_bil, integral_zero]

end Param

/-! ### The init array's rows -/

variable {m : ℕ}

lemma integral_row_comp {f : (Fin n → ℝ) → ℝ} (hf : AEStronglyMeasurable f (stdPi n)) (i : Fin m) :
    ∫ W, f (W i) ∂(Limits.weightLaw m n) = ∫ r, f r ∂(stdPi n) := by
  have hmp : MeasurePreserving (fun W : Fin m → Fin n → ℝ => W i) (Limits.weightLaw m n) (stdPi n) :=
    measurePreserving_eval (fun _ : Fin m => stdPi n) i
  have h := integral_map (μ := Limits.weightLaw m n) (φ := fun W : Fin m → Fin n → ℝ => W i) (f := f)
    hmp.measurable.aemeasurable (by rw [hmp.map_eq]; exact hf)
  rw [hmp.map_eq] at h
  exact h.symm

lemma allLp_W (i : Fin m) (a : Fin n) : AllLp (Limits.weightLaw m n) (fun W => W i a) :=
  (allLp_coord a).comp (measurePreserving_eval (fun _ : Fin m => stdPi n) i)

lemma var_stdPi {g : (Fin n → ℝ) → ℝ} (hg : MemLp g 2 (stdPi n)) :
    Var[g; stdPi n] = ∫ r, g r ^ 2 ∂(stdPi n) - (∫ r, g r ∂(stdPi n)) ^ 2 := by
  rw [variance_eq_sub hg]
  rfl

/-- E (Σ_i g_i(row_i))² = Σ_i Var g_i + (Σ_i E g_i)² for independent standard Gaussian rows. -/
lemma integral_rows_sq (g : Fin m → (Fin n → ℝ) → ℝ) (hg : ∀ i, MemLp (g i) 2 (stdPi n)) :
    ∫ W, (∑ i, g i (W i)) ^ 2 ∂(Limits.weightLaw m n)
      = ∑ i, Var[g i; stdPi n] + (∑ i, ∫ r, g i r ∂(stdPi n)) ^ 2 := by
  have hmp : ∀ i, MeasurePreserving (fun W : Fin m → Fin n → ℝ => W i) (Limits.weightLaw m n) (stdPi n) :=
    fun i => measurePreserving_eval (fun _ : Fin m => stdPi n) i
  have hX : ∀ i, MemLp (fun W : Fin m → Fin n → ℝ => g i (W i)) 2 (Limits.weightLaw m n) :=
    fun i => (hg i).comp_measurePreserving (hmp i)
  have hvar : Var[∑ i, fun W : Fin m → Fin n → ℝ => g i (W i); Limits.weightLaw m n]
      = ∑ i, Var[g i; stdPi n] := variance_sum_pi (μ := fun _ : Fin m => stdPi n) (X := g) hg
  have hS : MemLp (∑ i, fun W : Fin m → Fin n → ℝ => g i (W i)) 2 (Limits.weightLaw m n) :=
    memLp_finsetSum' _ fun i _ => hX i
  have hmean : ∫ W, (∑ i, g i (W i)) ∂(Limits.weightLaw m n) = ∑ i, ∫ r, g i r ∂(stdPi n) := by
    rw [integral_finsetSum _ fun i _ => (hX i).integrable one_le_two]
    exact Finset.sum_congr rfl fun i _ => integral_row_comp (hg i).aestronglyMeasurable i
  have h := variance_eq_sub hS
  rw [hvar] at h
  simp only [Pi.pow_apply, Finset.sum_apply] at h
  rw [hmean] at h
  linarith

lemma integral_prodcoord_sq (a b : Fin n) :
    ∫ r : Fin n → ℝ, (r a * r b) ^ 2 ∂(stdPi n) = if a = b then 3 else 1 := by
  by_cases h : a = b
  · subst h
    have hmp : MeasurePreserving (fun r : Fin n → ℝ => r a) (stdPi n) (gaussianReal 0 1) :=
      measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) a
    have h4 := integral_map (μ := stdPi n) (φ := fun r : Fin n → ℝ => r a) (f := fun x : ℝ => x ^ 4)
      hmp.measurable.aemeasurable (by fun_prop)
    rw [hmp.map_eq, Limits.integral_pow_four_gaussianReal] at h4
    rw [show (if a = a then (3 : ℝ) else 1) = 3 by simp]
    rw [show (fun r : Fin n → ℝ => (r a * r a) ^ 2) = fun r => (fun x : ℝ => x ^ 4) (r a) by
      funext r; ring, ← h4]
    simp
  · have hind : IndepFun (fun r : Fin n → ℝ => r a) (fun r => r b) (stdPi n) :=
      (iIndepFun_pi (X := fun _ (y : ℝ) => y) (μ := fun _ : Fin n => gaussianReal 0 1)
        (fun _ => aemeasurable_id)).indepFun h
    have hind2 : IndepFun (fun r : Fin n → ℝ => r a ^ 2) (fun r : Fin n → ℝ => r b ^ 2) (stdPi n) :=
      hind.comp (φ := fun x : ℝ => x ^ 2) (ψ := fun x : ℝ => x ^ 2) (by fun_prop) (by fun_prop)
    have hm := hind2.integral_mul_eq_mul_integral ((measurable_pi_apply a).pow_const 2).aestronglyMeasurable
      ((measurable_pi_apply b).pow_const 2).aestronglyMeasurable
    have e : ∀ c : Fin n, ∫ r : Fin n → ℝ, r c ^ 2 ∂(stdPi n) = 1 := fun c => by
      have := integral_coord_mul n c c
      simpa [sq] using this
    have hm' : ∫ r : Fin n → ℝ, r a ^ 2 * r b ^ 2 ∂(stdPi n)
        = (∫ r : Fin n → ℝ, r a ^ 2 ∂(stdPi n)) * ∫ r : Fin n → ℝ, r b ^ 2 ∂(stdPi n) := hm
    rw [show (if a = b then (3 : ℝ) else 1) = 1 by simp [h],
      show (fun r : Fin n → ℝ => (r a * r b) ^ 2) = fun r => r a ^ 2 * r b ^ 2 by funext r; ring, hm', e, e,
      one_mul]

/-- The shared Gram sum: E Σ_ab (Σ_i W_ia W_ib)² = m n (m + n + 1). -/
lemma integral_sharedGram (m n : ℕ) :
    ∫ W, ∑ a, ∑ b, (∑ i, W i a * W i b) ^ 2 ∂(Limits.weightLaw m n)
      = m * n * (m + n + 1) := by
  have hL : ∀ a b : Fin n, MemLp (fun r : Fin n → ℝ => r a * r b) 2 (stdPi n) :=
    fun a b => ((allLp_coord a).mul (allLp_coord b)).memLp_two
  have hint : ∀ a b : Fin n, Integrable (fun W : Fin m → Fin n → ℝ => (∑ i, W i a * W i b) ^ 2)
      (Limits.weightLaw m n) := fun a b =>
    (AllLp.sum _ fun i _ => (allLp_W i a).mul (allLp_W i b)).integrable_sq
  have hab : ∀ a b : Fin n, ∫ W, (∑ i, W i a * W i b) ^ 2 ∂(Limits.weightLaw m n)
      = m + if a = b then (m : ℝ) ^ 2 + m else 0 := by
    intro a b
    have h := integral_rows_sq (m := m) (fun _ r => r a * r b) fun _ => hL a b
    simp only [var_stdPi (hL a b), integral_coord_mul n a b, integral_prodcoord_sq a b, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
    rw [h]
    by_cases hab : a = b
    · simp [hab]
      ring
    · simp [hab]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hint a b]
  have hb : ∀ a : Fin n, ∫ W : Fin m → Fin n → ℝ, ∑ b, (∑ i, W i a * W i b) ^ 2 ∂(Limits.weightLaw m n)
      = ∑ b, ∫ W, (∑ i, W i a * W i b) ^ 2 ∂(Limits.weightLaw m n) :=
    fun a => integral_finsetSum _ fun b _ => hint a b
  simp_rw [hb, hab, Finset.sum_add_distrib]
  simp [Finset.sum_ite_eq]
  ring

/-- Independent matrices: E Σ_ab (Σ_i W_ia W'_ib)² = m n². -/
lemma integral_freshGram (m n : ℕ) :
    ∫ θ, ∑ a, ∑ b, (∑ i, θ.1 i a * θ.2 i b) ^ 2
        ∂((Limits.weightLaw m n).prod (Limits.weightLaw m n)) = m * n * n := by
  have hint : ∀ a b : Fin n, Integrable (fun θ : (Fin m → Fin n → ℝ) × (Fin m → Fin n → ℝ) =>
      (∑ i, θ.1 i a * θ.2 i b) ^ 2) ((Limits.weightLaw m n).prod (Limits.weightLaw m n)) := fun a b =>
    (AllLp.sum _ fun i _ => ((allLp_W i a).comp measurePreserving_fst).mul
      ((allLp_W i b).comp measurePreserving_snd)).integrable_sq
  have hab : ∀ a b : Fin n, ∫ θ, (∑ i, θ.1 i a * θ.2 i b) ^ 2
      ∂((Limits.weightLaw m n).prod (Limits.weightLaw m n)) = m := by
    intro a b
    rw [integral_prod _ (hint a b)]
    have hin : ∀ W : Fin m → Fin n → ℝ, ∫ W', (∑ i, W i a * W' i b) ^ 2 ∂(Limits.weightLaw m n)
        = ∑ i, W i a ^ 2 := by
      intro W
      have hg : ∀ i, MemLp (fun r : Fin n → ℝ => W i a * r b) 2 (stdPi n) :=
        fun i => (memLp_coordPi b).const_mul _
      have h := integral_rows_sq (m := m) (fun i r => W i a * r b) hg
      have hmean : ∀ i, ∫ r : Fin n → ℝ, W i a * r b ∂(stdPi n) = 0 := fun i => by
        rw [integral_const_mul, integral_coord, mul_zero]
      have hvar : ∀ i, Var[fun r : Fin n → ℝ => W i a * r b; stdPi n] = W i a ^ 2 := fun i => by
        rw [var_stdPi (hg i), hmean i]
        simp_rw [mul_pow, integral_const_mul]
        have := integral_coord_mul n b b
        rw [show (if b = b then (1 : ℝ) else 0) = 1 by simp] at this
        rw [show (fun r : Fin n → ℝ => r b ^ 2) = fun r => r b * r b by funext r; ring, this]
        ring
      simp only [hvar, hmean, Finset.sum_const_zero] at h
      simpa using h
    simp_rw [hin]
    rw [integral_finsetSum _ fun i _ => (allLp_W i a).integrable_sq]
    have e : ∀ i : Fin m, ∫ W : Fin m → Fin n → ℝ, W i a ^ 2 ∂(Limits.weightLaw m n) = 1 := fun i => by
      rw [integral_row_comp (f := fun r : Fin n → ℝ => r a ^ 2)
        ((measurable_pi_apply a).pow_const 2).aestronglyMeasurable i]
      have := integral_coord_mul n a a
      simpa [sq] using this
    simp [e]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => hint a b]
  have hb : ∀ a : Fin n, ∫ θ : (Fin m → Fin n → ℝ) × (Fin m → Fin n → ℝ), ∑ b, (∑ i, θ.1 i a * θ.2 i b) ^ 2
        ∂((Limits.weightLaw m n).prod (Limits.weightLaw m n))
      = ∑ b, ∫ θ, (∑ i, θ.1 i a * θ.2 i b) ^ 2 ∂((Limits.weightLaw m n).prod (Limits.weightLaw m n)) :=
    fun a => integral_finsetSum _ fun b _ => hint a b
  simp_rw [hb, hab]
  simp
  ring

/-! ### The executed readouts -/

/-- F = (1/√m) Σ_i (Wu)_i (Wv)_i with the executed `Ops.linear` (factor 1/√n), one shared matrix W. -/
def sharedReadout (m n : ℕ) (ω : (Fin m → Fin n → ℝ) × ((Fin n → ℝ) × (Fin n → ℝ))) : ℝ :=
  (∑ i, Ops.linear (1 / Real.sqrt n) ω.1 ω.2.1 i * Ops.linear (1 / Real.sqrt n) ω.1 ω.2.2 i) / Real.sqrt m

/-- The same with independent matrices W (for u) and W' (for v). -/
def freshReadout (m n : ℕ)
    (ω : ((Fin m → Fin n → ℝ) × (Fin m → Fin n → ℝ)) × ((Fin n → ℝ) × (Fin n → ℝ))) : ℝ :=
  (∑ i, Ops.linear (1 / Real.sqrt n) ω.1.1 ω.2.1 i * Ops.linear (1 / Real.sqrt n) ω.1.2 ω.2.2 i) /
    Real.sqrt m

lemma bil_gram (W W' : Fin m → Fin n → ℝ) (u v : Fin n → ℝ) :
    bil (fun a b => ∑ i, W i a * W' i b) u v
      = ∑ i, (∑ a, W i a * u a) * (∑ b, W' i b * v b) := by
  have h1 : ∀ i, (∑ a, W i a * u a) * (∑ b, W' i b * v b) = ∑ a, ∑ b, W i a * W' i b * u a * v b :=
    fun i => by
      rw [Finset.sum_mul_sum]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
  calc bil (fun a b => ∑ i, W i a * W' i b) u v
      = ∑ a, ∑ b, ∑ i, W i a * W' i b * u a * v b := by simp only [bil, Finset.sum_mul]
    _ = ∑ a, ∑ i, ∑ b, W i a * W' i b * u a * v b := Finset.sum_congr rfl fun a _ => Finset.sum_comm
    _ = ∑ i, ∑ a, ∑ b, W i a * W' i b * u a * v b := Finset.sum_comm
    _ = ∑ i, (∑ a, W i a * u a) * (∑ b, W' i b * v b) := by simp only [h1]

/-- Scale of the executed readout in the raw bilinear form: F = κ Σ_i (Σ_a W_ia u_a)(Σ_b W'_ib v_b). -/
def kappa (m n : ℕ) : ℝ := (1 / Real.sqrt n) ^ 2 / Real.sqrt m

lemma kappa_sq (m n : ℕ) : kappa m n ^ 2 = 1 / (n : ℝ) ^ 2 / m := by
  unfold kappa
  have hn2 : (1 / Real.sqrt n) ^ 2 = 1 / (n : ℝ) := by
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg n), one_pow]
  rw [div_pow, hn2, Real.sq_sqrt (Nat.cast_nonneg m)]
  ring

lemma sharedReadout_eq (m n : ℕ) (ω : (Fin m → Fin n → ℝ) × ((Fin n → ℝ) × (Fin n → ℝ))) :
    sharedReadout m n ω
      = kappa m n * bilS (fun W a b => ∑ i, W i a * W i b) ω := by
  simp only [sharedReadout, bilS, bil_gram, kappa, Ops.linear_apply]
  rw [Finset.mul_sum, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  field_simp

lemma freshReadout_eq (m n : ℕ)
    (ω : ((Fin m → Fin n → ℝ) × (Fin m → Fin n → ℝ)) × ((Fin n → ℝ) × (Fin n → ℝ))) :
    freshReadout m n ω = kappa m n * bilS (fun θ a b => ∑ i, θ.1 i a * θ.2 i b) ω := by
  simp only [freshReadout, bilS, bil_gram, kappa, Ops.linear_apply]
  rw [Finset.mul_sum, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  field_simp

lemma allLp_gram (m n : ℕ) (a b : Fin n) :
    AllLp (Limits.weightLaw m n) fun W : Fin m → Fin n → ℝ => ∑ i, W i a * W i b :=
  AllLp.sum _ fun i _ => (allLp_W i a).mul (allLp_W i b)

lemma allLp_freshGram (m n : ℕ) (a b : Fin n) :
    AllLp ((Limits.weightLaw m n).prod (Limits.weightLaw m n))
      fun θ : (Fin m → Fin n → ℝ) × (Fin m → Fin n → ℝ) => ∑ i, θ.1 i a * θ.2 i b :=
  AllLp.sum _ fun i _ => ((allLp_W i a).comp measurePreserving_fst).mul
    ((allLp_W i b).comp measurePreserving_snd)

/-- **Shared-matrix readout at init:** E F = 0 and E F² = 1 + (m+1)/n (= 2 + 1/d for m = n = d). -/
theorem shared_second_moment {m n : ℕ} (hm : 0 < m) (hn : 0 < n) :
    ∫ ω, sharedReadout m n ω ∂((Limits.weightLaw m n).prod (uvLaw n)) = 0 ∧
    ∫ ω, sharedReadout m n ω ^ 2 ∂((Limits.weightLaw m n).prod (uvLaw n)) = 1 + ((m : ℝ) + 1) / n := by
  simp only [sharedReadout_eq]
  refine ⟨?_, ?_⟩
  · rw [integral_const_mul, integral_bilS (allLp_gram m n), mul_zero]
  · simp_rw [mul_pow]
    rw [integral_const_mul, integral_bilS_sq (allLp_gram m n), integral_sharedGram, kappa_sq m n]
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp
    ring

/-- **Independent matrices:** E F = 0 and E F² = 1 (the fresh-reader value). -/
theorem fresh_second_moment {m n : ℕ} (hm : 0 < m) (hn : 0 < n) :
    ∫ ω, freshReadout m n ω
        ∂(((Limits.weightLaw m n).prod (Limits.weightLaw m n)).prod (uvLaw n)) = 0 ∧
    ∫ ω, freshReadout m n ω ^ 2
        ∂(((Limits.weightLaw m n).prod (Limits.weightLaw m n)).prod (uvLaw n)) = 1 := by
  simp only [freshReadout_eq]
  refine ⟨?_, ?_⟩
  · rw [integral_const_mul, integral_bilS (allLp_freshGram m n), mul_zero]
  · simp_rw [mul_pow]
    rw [integral_const_mul, integral_bilS_sq (allLp_freshGram m n), integral_freshGram, kappa_sq m n]
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    field_simp

end TensorEngine.ReadoutL2
