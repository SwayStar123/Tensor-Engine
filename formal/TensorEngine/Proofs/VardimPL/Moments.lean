/- p7c Theorem 1 (§§4–5) on the shipped evaluator, for vector-only, moment-free programs with no initial arrays (the
   first input is the constant f₀·1): every instruction of a pseudo-Lipschitz program has width-uniform empirical
   class-averaged moments of every natural order q. Strong induction over instructions: the `K`-clipped program
   is Lipschitz (moments `O(K^{p k})` per root), its gap is bounded by predecessor moments, and the layer cake
   closes. -/
import TensorEngine.Proofs.VardimPL.LipMoments
import TensorEngine.Proofs.VardimPL.Clip
import TensorEngine.Proofs.VardimPL.LayerCake
import TensorEngine.Proofs.VardimPL.Witness

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

/-- The step's moment bound: the layer cake at `a = p k + 1`, `β = (k + 1) p + a (q + 1)`. -/
def plMoment (R J B L : ℝ) (p : ℕ) (Mo : ℕ → ℕ → ℝ) (k q : ℕ) : ℝ :=
  1 + 2 ^ (4 * q) * (lipMoment R J B (2 * q) k * ((1 + L) * 3 ^ p) ^ k) ^ (4 * q) +
    4 * q / 3 * clipErr R J L p Mo k ((k + 1) * p + (p * k + 1) * (q + 1))

/-- For `K ≥ 1`, `1 + L (1 + 2K)^p ≤ (1 + L) 3^p K^p`. -/
private theorem one_add_clipLip_le {L : ℝ} (hL : 0 ≤ L) (p : ℕ) {K : ℝ} (hK : 1 ≤ K) :
    1 + L * (1 + 2 * K) ^ p ≤ (1 + L) * 3 ^ p * K ^ p := by
  have h3 : (1 + 2 * K) ^ p ≤ 3 ^ p * K ^ p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by linarith) (by linarith) p
  have h1 : 1 ≤ 3 ^ p * K ^ p :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by norm_num)) (one_le_pow₀ hK)
  nlinarith [mul_le_mul_of_nonneg_left h3 hL]

/-- A nonnegative measurable function with `∫⁻ ≤ c`, `c ≥ 0`, is integrable with integral at most `c`. -/
private theorem integrable_integral_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ}
    {c : ℝ} (hf : Measurable f) (hf0 : ∀ ω, 0 ≤ f ω) (hc : 0 ≤ c)
    (h : ∫⁻ ω, ENNReal.ofReal (f ω) ∂μ ≤ ENNReal.ofReal c) :
    Integrable f μ ∧ ∫ ω, f ω ∂μ ≤ c := by
  have hnn : 0 ≤ᵐ[μ] f := ae_of_all _ hf0
  refine ⟨⟨hf.aestronglyMeasurable,
    (hasFiniteIntegral_iff_ofReal hnn).2 (h.trans_lt ENNReal.ofReal_lt_top)⟩, ?_⟩
  rw [integral_eq_lintegral_of_nonneg_ae hnn hf.aestronglyMeasurable]
  exact ENNReal.toReal_le_of_le_ofReal hc h

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L B R : ℝ} {p : ℕ}

/-- The induction step: predecessor moment tables give instruction `k` moments of every order. -/
private theorem lintegral_empMoment_step (P : PLProgram S T L p) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B)
    {k : ℕ} (hk : k < T) {Mo : ℕ → ℕ → ℝ} {N : C → ℕ} {ν : ℝ} (hB : Balanced N R ν)
    (hMo : ∀ j < k, ∀ r : ℕ, ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤ ENNReal.ofReal (Mo j r))
    (q : ℕ) :
    0 ≤ plMoment R (S.M + 1) B L p Mo k q ∧
      ∫⁻ W, ENNReal.ofReal (empMoment S N W k q) ∂law S N ≤
        ENNReal.ofReal (plMoment R (S.M + 1) B L p Mo k q) := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb k hk)
  have hJ : (S.M : ℝ) ≤ S.M + 1 := by linarith
  have hJ1 : (1 : ℝ) ≤ S.M + 1 := by linarith [Nat.cast_nonneg (α := ℝ) S.M]
  have hKs := Kstar_nonneg R (S.M + 1)
  set a := p * k + 1
  set β := (k + 1) * p + a * (q + 1)
  set C₁ := (lipMoment R (S.M + 1) B (2 * q) k * ((1 + L) * 3 ^ p) ^ k) ^ (4 * q)
  set C₂ := clipErr R (S.M + 1) L p Mo k β
  have hlm : 0 ≤ lipMoment R (S.M + 1) B (2 * q) k := by
    unfold lipMoment
    positivity
  have hC₁ : 0 ≤ C₁ := by positivity
  have hC₂ : 0 ≤ C₂ := by
    unfold C₂ clipErr
    positivity
  have hM0 : 0 ≤ plMoment R (S.M + 1) B L p Mo k q := by
    unfold plMoment
    positivity
  refine ⟨hM0, ?_⟩
  set n := N (S.outputClass k)
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hB.pos (S.outputClass k)
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · have h1 : ∀ W, empMoment S N W k 0 = 1 := fun W => by simp [empMoment, n, hn0.ne']
    simp_rw [h1]
    rw [lintegral_const, measure_univ, mul_one]
    exact ENNReal.ofReal_le_ofReal (by simp [plMoment])
  have : Nonempty (Fin n) := ⟨⟨0, by exact_mod_cast hn0⟩⟩
  have key := adaptive_clipping_closes_moments (μ := law S N) (ι := Fin n) (a := a) (P := p * k) hq (by omega)
    (by omega) hC₁ hC₂ (y := fun i W => outVec S N W k i)
    (z := fun K i W => outVec (S.clipped (max K 0)) N W k i)
    (fun i => (P.continuous_outVec N hk i).measurable)
    (fun K i => ((P.clipped (le_max_right K 0)).toPL.continuous_outVec N hk i).measurable) ?_ ?_
  · simp only [Fintype.card_fin] at key
    exact key
  · intro K hK1
    have hK : max K 0 = K := max_eq_left (by linarith)
    have h := lintegral_empMoment_le (S.clipped (max K 0)) (P.clipped (le_max_right K 0))
      (fun j hj => (clipped_bias (le_max_right K 0) j).symm ▸ hb j hj) hB hJ hJ1 hk (a := 2 * q) (by omega)
    simp only [Fintype.card_fin]
    rw [show 4 * q = 2 * (2 * q) by ring]
    refine h.trans (ENNReal.ofReal_le_ofReal ?_)
    rw [hK]
    calc (lipMoment R (S.M + 1) B (2 * q) k * (1 + L * (1 + 2 * K) ^ p) ^ k) ^ (2 * (2 * q))
        ≤ (lipMoment R (S.M + 1) B (2 * q) k * ((1 + L) * 3 ^ p * K ^ p) ^ k) ^ (2 * (2 * q)) :=
          pow_le_pow_left₀ (by positivity)
            (mul_le_mul_of_nonneg_left
              (pow_le_pow_left₀ (by positivity) (one_add_clipLip_le hL p hK1) k) hlm) _
      _ = C₁ * K ^ (2 * (2 * q) * (p * k)) := by
          simp only [C₁]
          rw [mul_pow (_ * _) (K ^ p), ← pow_mul, show 4 * q = 2 * (2 * q) by ring]
          ring
  · intro K hK1
    have hK : max K 0 = K := max_eq_left (by linarith)
    have hg : ∀ W, (∑ i, (outVec S N W k i - outVec (S.clipped (max K 0)) N W k i) ^ 2) /
        (Fintype.card (Fin n) : ℝ) = clipGap S N (max K 0) W k ^ 2 := fun W => by
      rw [clipGap, div_pow, Real.sq_sqrt hn0.le, EuclideanSpace.real_norm_sq_eq, Fintype.card_fin]
      rfl
    refine (lintegral_congr fun W => congrArg ENNReal.ofReal (hg W)).trans_le
      ((prefix_clipping_error_from_predecessor_moments N P hB hJ hJ1 hk hMo β (hK.symm ▸ hK1)).trans_eq ?_)
    have hK0 : K ≠ 0 := by linarith
    rw [hK, show 2 * β = 2 * ((k + 1) * p) + 2 * a * (q + 1) by ring, pow_add,
      mul_comm (clipErr _ _ _ _ _ _ _), mul_div_mul_left _ _ (pow_ne_zero _ hK0)]

/-- Strong induction over instructions: each one has a width-uniform table of moments of every order. -/
private theorem exists_moment_table (P : PLProgram S T L p) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B) :
    ∀ k < T, ∃ M : ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ q : ℕ,
      0 ≤ M q ∧ ∫⁻ W, ENNReal.ofReal (empMoment S N W k q) ∂law S N ≤ ENNReal.ofReal (M q) := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    choose! Mo hMo using fun j (hj : j < k) => ih j hj (by omega)
    exact ⟨plMoment R (S.M + 1) B L p Mo k, fun N ν hB q =>
      lintegral_empMoment_step P hb hk hB (fun j hj r => (hMo j hj N ν hB r).2) q⟩

/-- p7c Theorem 1 for vector-only, moment-free programs with no initial arrays (the first input is the constant
    f₀·1): width-uniform empirical class-averaged moments of every instruction, every natural order q. -/
theorem uniform_moments_pl {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L B R : ℝ} {p : ℕ}
    (P : PLProgram S T L p) (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℕ,
      Integrable (fun W => empMoment S N W k q) (law S N) ∧ ∫ W, empMoment S N W k q ∂law S N ≤ M k q := by
  choose! M hM using exists_moment_table (R := R) P hb
  refine ⟨M, fun N ν hB k hk q => ?_⟩
  obtain ⟨h0, h⟩ := hM k hk N ν hB q
  exact integrable_integral_le (P.measurable_empMoment N hk q) (fun W => empMoment_nonneg N W k q) h0 h

/-- Theorem 1 for the SwiGLU-type witness (pseudo-Lipschitz of degree 1). -/
theorem swiglu_uniform_moments (R : ℝ) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : Bool → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < 5, ∀ q : ℕ,
      Integrable (fun W => empMoment swigluSpec N W k q) (law swigluSpec N) ∧
        ∫ W, empMoment swigluSpec N W k q ∂law swigluSpec N ≤ M k q :=
  uniform_moments_pl swigluSpec swigluSpec_pl fun k _ => swigluSpec_bias k

/-- Theorem 1 for the transpose-reusing `Aᵀ ReLU(A·1)` witness. -/
theorem reluGram_uniform_moments (R : ℝ) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < 2, ∀ q : ℕ,
      Integrable (fun W => empMoment reluGramSpec N W k q) (law reluGramSpec N) ∧
        ∫ W, empMoment reluGramSpec N W k q ∂law reluGramSpec N ≤ M k q :=
  uniform_moments_pl reluGramSpec reluGramSpec_pl fun k _ => reluGramSpec_bias k

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.uniform_moments_pl
#print axioms TensorEngine.VardimReal.swiglu_uniform_moments
#print axioms TensorEngine.VardimReal.reluGram_uniform_moments
