/- First Gaussian chaos of a square-integrable function of a standard Gaussian vector ξ ~ N(0, I_k) (`stdPi k`):
   the orthogonal projection of f onto span{1, ξ_1, ..., ξ_k} in L²(N(0, I_k)) (gpt-6-pro p24, Lemma 4.1).

   * `chaosB f = E f`, `chaosA f j = E[ξ_j f]`, `chaosR f = f − b − Σ_j a_j ξ_j`.
   * `firstChaos_pythagoras`: E(f − c − Σ e_j ξ_j)² = E R² + (b − c)² + Σ_j (a_j − e_j)² for all (c, e).
   * Hence the projection is the unique L²-best affine Gaussian functional (`firstChaos_best`,
     `firstChaos_best_iff`), Var f = Σ a_j² + E R² (`variance_firstChaos`), and f lies within δ in L² of an affine
     functional of ξ iff E R² ≤ δ² (`firstChaos_criterion`). This is a criterion for an affine representation in the
     original coordinates only: a Gaussian limit can arise without it. By Gaussian integration by parts
     (`stein_stdPi`), a_j = E ∂_j f for smooth f. -/
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.ReadoutL2

open Programs

variable {k : ℕ}

/-- The affine Gaussian functional c + Σ_j e_j ξ_j. -/
def aff (c : ℝ) (e : Fin k → ℝ) (ξ : Fin k → ℝ) : ℝ := c + ∑ j, e j * ξ j

/-- Zeroth chaos coefficient b = E f. -/
def chaosB (f : (Fin k → ℝ) → ℝ) : ℝ := ∫ ξ, f ξ ∂(stdPi k)

/-- First chaos coefficients a_j = E[ξ_j f]. -/
def chaosA (f : (Fin k → ℝ) → ℝ) (j : Fin k) : ℝ := ∫ ξ, ξ j * f ξ ∂(stdPi k)

/-- The residual R = f − b − Σ_j a_j ξ_j. -/
def chaosR (f : (Fin k → ℝ) → ℝ) (ξ : Fin k → ℝ) : ℝ := f ξ - aff (chaosB f) (chaosA f) ξ

lemma memLp_coordPi (j : Fin k) : MemLp (fun ξ : Fin k → ℝ => ξ j) 2 (stdPi k) := memLp_coord j

lemma memLp_aff (c : ℝ) (e : Fin k → ℝ) : MemLp (aff c e) 2 (stdPi k) :=
  (memLp_const c).add (memLp_finsetSum _ fun j _ => (memLp_coordPi j).const_mul (e j))

lemma integrable_coord_mul {h : (Fin k → ℝ) → ℝ} (hh : MemLp h 2 (stdPi k)) (j : Fin k) :
    Integrable (fun ξ => ξ j * h ξ) (stdPi k) :=
  (memLp_coordPi j).integrable_mul hh

lemma aff_sub (c c' : ℝ) (e e' : Fin k → ℝ) (ξ : Fin k → ℝ) :
    aff c e ξ - aff c' e' ξ = aff (c - c') (e - e') ξ := by
  simp only [aff, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
  ring

/-- E[h · (c + Σ_j e_j ξ_j)] = c E h + Σ_j e_j E[ξ_j h]. -/
lemma integral_mul_aff {h : (Fin k → ℝ) → ℝ} (hh : MemLp h 2 (stdPi k)) (c : ℝ) (e : Fin k → ℝ) :
    ∫ ξ, h ξ * aff c e ξ ∂(stdPi k) = c * ∫ ξ, h ξ ∂(stdPi k) + ∑ j, e j * ∫ ξ, ξ j * h ξ ∂(stdPi k) := by
  have hpt : (fun ξ => h ξ * aff c e ξ) = fun ξ => c * h ξ + ∑ j, e j * (ξ j * h ξ) := by
    funext ξ
    simp only [aff, mul_add, Finset.mul_sum]
    congr 1
    · ring
    · exact Finset.sum_congr rfl fun j _ => by ring
  have hs : ∀ j ∈ (univ : Finset (Fin k)), Integrable (fun ξ => e j * (ξ j * h ξ)) (stdPi k) :=
    fun j _ => (integrable_coord_mul hh j).const_mul (e j)
  rw [hpt, integral_add ((hh.integrable one_le_two).const_mul c) (integrable_finsetSum _ hs),
    integral_const_mul, integral_finsetSum _ hs]
  simp only [integral_const_mul]

lemma memLp_one : MemLp (fun _ : Fin k → ℝ => (1 : ℝ)) 2 (stdPi k) := memLp_const 1

/-- The chaos coefficients of an affine functional are its own coefficients: E aff = c. -/
lemma chaosB_aff (c : ℝ) (e : Fin k → ℝ) : chaosB (aff c e) = c := by
  have h := integral_mul_aff memLp_one c e
  simp only [one_mul, mul_one, integral_const, probReal_univ, smul_eq_mul] at h
  rw [chaosB, h]
  simp [integral_coord]

/-- E[ξ_i aff] = e_i. -/
lemma chaosA_aff (c : ℝ) (e : Fin k → ℝ) (i : Fin k) : chaosA (aff c e) i = e i := by
  rw [chaosA, integral_mul_aff (memLp_coordPi i) c e, integral_coord]
  simp [integral_coord_mul]

lemma memLp_chaosR {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) : MemLp (chaosR f) 2 (stdPi k) :=
  hf.sub (memLp_aff _ _)

/-- The residual is orthogonal to constants: E R = 0. -/
lemma integral_chaosR {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) : ∫ ξ, chaosR f ξ ∂(stdPi k) = 0 := by
  rw [show (fun ξ => chaosR f ξ) = fun ξ => f ξ - aff (chaosB f) (chaosA f) ξ from rfl,
    integral_sub (hf.integrable one_le_two) ((memLp_aff _ _).integrable one_le_two)]
  have := chaosB_aff (chaosB f) (chaosA f)
  rw [chaosB] at this
  rw [this, chaosB, sub_self]

/-- The residual is orthogonal to every coordinate: E[ξ_i R] = 0. -/
lemma integral_coord_mul_chaosR {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) (i : Fin k) :
    ∫ ξ, ξ i * chaosR f ξ ∂(stdPi k) = 0 := by
  have hpt : (fun ξ => ξ i * chaosR f ξ) = fun ξ => ξ i * f ξ - ξ i * aff (chaosB f) (chaosA f) ξ := by
    funext ξ
    rw [chaosR, mul_sub]
  rw [hpt, integral_sub (integrable_coord_mul hf i) (integrable_coord_mul (memLp_aff _ _) i)]
  have := chaosA_aff (chaosB f) (chaosA f) i
  rw [chaosA] at this
  rw [this, chaosA, sub_self]

/-- **Pythagoras for the first chaos (p24 Lemma 4.1, (4.2)).** For f ∈ L²(N(0, I_k)) and every affine functional
    c + Σ_j e_j ξ_j: E(f − c − Σ e_j ξ_j)² = E R² + (b − c)² + Σ_j (a_j − e_j)². -/
theorem firstChaos_pythagoras {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) (c : ℝ) (e : Fin k → ℝ) :
    ∫ ξ, (f ξ - aff c e ξ) ^ 2 ∂(stdPi k)
      = ∫ ξ, chaosR f ξ ^ 2 ∂(stdPi k) + (chaosB f - c) ^ 2 + ∑ j, (chaosA f j - e j) ^ 2 := by
  have hR := memLp_chaosR hf
  have hg := memLp_aff (chaosB f - c) (chaosA f - e)
  have hpt : (fun ξ => (f ξ - aff c e ξ) ^ 2) = fun ξ => (chaosR f ξ ^ 2
      + 2 * (chaosR f ξ * aff (chaosB f - c) (chaosA f - e) ξ))
      + aff (chaosB f - c) (chaosA f - e) ξ * aff (chaosB f - c) (chaosA f - e) ξ := by
    funext ξ
    rw [← aff_sub, chaosR]
    ring
  have hRg : Integrable (fun ξ => chaosR f ξ * aff (chaosB f - c) (chaosA f - e) ξ) (stdPi k) :=
    hR.integrable_mul hg
  have hgg : Integrable (fun ξ => aff (chaosB f - c) (chaosA f - e) ξ * aff (chaosB f - c) (chaosA f - e) ξ)
      (stdPi k) := hg.integrable_mul hg
  have h12 : Integrable (fun ξ => chaosR f ξ ^ 2 + 2 * (chaosR f ξ * aff (chaosB f - c) (chaosA f - e) ξ))
      (stdPi k) := hR.integrable_sq.add (hRg.const_mul 2)
  rw [hpt, integral_add h12 hgg,
    integral_add hR.integrable_sq (hRg.const_mul 2), integral_const_mul, integral_mul_aff hR,
    integral_chaosR hf, integral_mul_aff hg]
  have hB : ∫ ξ, aff (chaosB f - c) (chaosA f - e) ξ ∂(stdPi k) = chaosB f - c := chaosB_aff _ _
  have hA : ∀ j, ∫ ξ, ξ j * aff (chaosB f - c) (chaosA f - e) ξ ∂(stdPi k) = chaosA f j - e j :=
    chaosA_aff _ _
  simp only [integral_coord_mul_chaosR hf, hB, hA, mul_zero, Finset.sum_const_zero, add_zero, sq,
    Pi.sub_apply]
  ring

/-- The projection is an L²-best affine approximation: E R² ≤ E(f − c − Σ e_j ξ_j)². -/
theorem firstChaos_best {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) (c : ℝ) (e : Fin k → ℝ) :
    ∫ ξ, chaosR f ξ ^ 2 ∂(stdPi k) ≤ ∫ ξ, (f ξ - aff c e ξ) ^ 2 ∂(stdPi k) := by
  rw [firstChaos_pythagoras hf]
  have : 0 ≤ ∑ j, (chaosA f j - e j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  nlinarith [sq_nonneg (chaosB f - c)]

/-- The best affine approximation is unique: it attains E R² iff (c, e) = (b, a). -/
theorem firstChaos_best_iff {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) (c : ℝ) (e : Fin k → ℝ) :
    ∫ ξ, (f ξ - aff c e ξ) ^ 2 ∂(stdPi k) = ∫ ξ, chaosR f ξ ^ 2 ∂(stdPi k) ↔ c = chaosB f ∧ e = chaosA f := by
  rw [firstChaos_pythagoras hf]
  have hs : 0 ≤ ∑ j, (chaosA f j - e j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  constructor
  · intro h
    have hb : (chaosB f - c) ^ 2 = 0 := by nlinarith [sq_nonneg (chaosB f - c)]
    have hsum : ∑ j, (chaosA f j - e j) ^ 2 = 0 := by nlinarith [sq_nonneg (chaosB f - c)]
    rw [Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg _] at hsum
    refine ⟨by nlinarith [pow_eq_zero_iff (n := 2) (a := chaosB f - c) two_ne_zero |>.1 hb], funext fun j => ?_⟩
    have := pow_eq_zero_iff (n := 2) two_ne_zero |>.1 (hsum j (mem_univ j))
    linarith
  · rintro ⟨rfl, rfl⟩
    simp

/-- Variance splits into the first chaos and the residual: Var f = Σ_j a_j² + E R². -/
theorem variance_firstChaos {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) :
    Var[f; stdPi k] = ∑ j, chaosA f j ^ 2 + ∫ ξ, chaosR f ξ ^ 2 ∂(stdPi k) := by
  rw [variance_eq_integral hf.aestronglyMeasurable.aemeasurable]
  have h := firstChaos_pythagoras hf (chaosB f) 0
  simp only [aff, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero, sub_self, sub_zero] at h
  rw [show (∫ ξ, f ξ ∂(stdPi k)) = chaosB f from rfl, h]
  ring

/-- **The L² criterion (p24 Lemma 4.1).** f is within δ of some affine functional of ξ in L²(N(0, I_k)) iff
    E R² ≤ δ². -/
theorem firstChaos_criterion {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) (δ : ℝ) :
    (∃ c e, ∫ ξ, (f ξ - aff c e ξ) ^ 2 ∂(stdPi k) ≤ δ ^ 2) ↔ ∫ ξ, chaosR f ξ ^ 2 ∂(stdPi k) ≤ δ ^ 2 := by
  constructor
  · rintro ⟨c, e, h⟩
    exact (firstChaos_best hf c e).trans h
  · intro h
    exact ⟨chaosB f, chaosA f, ((firstChaos_best_iff hf _ _).2 ⟨rfl, rfl⟩).le.trans h⟩

end TensorEngine.ReadoutL2
