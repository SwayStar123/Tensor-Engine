/- The conditional fluctuation of the error split (its first term).

   On a measurable set S of good prefixes with leverages ≤ ½, row i of the new array is (u_i, a_i + σ_i ζ_i) with ζ =
   D^{-1/2}(I − P_U)e for the fresh column e ~ N(0, I_n) (`resGen_snocCol_row`). For a Borel test F, row concentration
   for projected innovations (`projected_innovation_concentration`) bounds, prefix by prefix, the deviation of (1/n) Σ_i
   F(row_i) from its conditional mean (1/n) Σ_i K_i, K_i = E F(u_i, a_i + σ_i N) (`condK`), by 𝒢(s, M, η)/nˢ when the
   average moment of order 4s + 4 is ≤ M (`stdPi_projected_le`); integrating over the prefix gives the same bound on S
   (`cond_fluct_le`). Both hold for the average over the first r ≤ n rows with r in place of n, the moments needed on
   those rows only. -/
import TensorEngine.Proofs.Programs.Measurable.ACStep
import TensorEngine.Proofs.Programs.Measurable.RowConcentration

open Finset Matrix MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- Row concentration for projected innovations on N(0, I_n), first r rows:
    P(|winAvg_r (g_i((D^{-1/2}(I − P)e)_i) − E g_i(N))| ≥ η) ≤ 𝒢(s, M, η)/rˢ. -/
lemma stdPi_projected_le {n : ℕ} {P : Matrix (Fin n) (Fin n) ℝ} (hs : Pᵀ = P) (hP : P * P = P)
    (hlev : ∀ i, P i i ≤ 1 / 2) (s : ℕ) {g : Fin n → ℝ → ℝ} (hg : ∀ i, Measurable (g i))
    (hm : ∀ i, MemLp (g i) (4 * s + 4 : ℕ) (gaussianReal 0 1)) {Mb η : ℝ} (hη : 0 < η) {r : ℕ} (hr : r ≤ n)
    (hM : winAvg r (fun i => ∫ x, |g i x| ^ (4 * s + 4) ∂gaussianReal 0 1) ≤ Mb) :
    stdPi n {e | η ≤ |winAvg r fun i => g i ((projStd P *ᵥ e) i) - ∫ x, g i x ∂gaussianReal 0 1|} ≤
      ENNReal.ofReal (concG s Mb η / r ^ s) := by
  have h := projected_innovation_concentration hs hP hlev s hg hm hη hr hM
  set B := {x : EuclideanSpace ℝ (Fin n) | η ≤ |winAvg r fun i =>
    g i (toEuclideanCLM (𝕜 := ℝ) (projStd P) x i) - ∫ x, g i x ∂gaussianReal 0 1|}
  have hB : MeasurableSet B :=
    measurableSet_le measurable_const (measurable_winAvg r fun i =>
      ((hg i).comp ((EuclideanSpace.proj i).continuous.measurable.comp
        (toEuclideanCLM (𝕜 := ℝ) (projStd P)).continuous.measurable)).sub_const _).abs
  have hpre : WithLp.toLp 2 ⁻¹' B =
      {e | η ≤ |winAvg r fun i => g i ((projStd P *ᵥ e) i) - ∫ x, g i x ∂gaussianReal 0 1|} := by
    ext e
    simp [B]
  rw [← hpre, ← Measure.map_apply (WithLp.measurable_toLp 2 _) hB, stdPi, map_pi_eq_stdGaussian,
    ← ENNReal.ofReal_toReal (measure_ne_top _ _)]
  exact ENNReal.ofReal_le_ofReal h

variable {M n k : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {X : GenX.InMap} {SX SU : Finset ℕ}

variable (mat tr X SX SU) in
/-- The new-coordinate test z ↦ F(u_i, a_i + σ_i z) of row i at the prefix f. -/
def condF (F : (Fin (k + 1) → ℝ) → ℝ) (f : Fin n → Fin k → ℝ) (i : Fin n) (z : ℝ) : ℝ :=
  F (Fin.snoc (α := fun _ => ℝ) (GenX.resGen mat tr X k f i)
    (condMean mat tr X SX SU f i + condScale mat tr X SU f i * z))

variable (mat tr X SX SU) in
/-- The conditional mean K_i = E F(u_i, a_i + σ_i N). -/
def condK (F : (Fin (k + 1) → ℝ) → ℝ) (f : Fin n → Fin k → ℝ) (i : Fin n) : ℝ :=
  ∫ z, condF mat tr X SX SU F f i z ∂gaussianReal 0 1

/-- On a good prefix, row i of the new array is (u_i, a_i + σ_i ζ_i) with ζ = D^{-1/2}(I − P_U)e. -/
lemma resGen_snocCol_row {S : Set (Fin n → Fin k → ℝ)} (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k) {p : (Fin n → Fin k → ℝ) × (Fin n → ℝ)}
    (hp : p.1 ∈ S) (hg : GoodPrefix (k := k) mat tr X SX SU p.1) (i : Fin n) :
    GenX.resGen mat tr X (k + 1) (snocCol p) i = Fin.snoc (α := fun _ => ℝ) (GenX.resGen mat tr X k p.1 i)
      (condMean mat tr X SX SU p.1 i + condScale mat tr X SU p.1 i *
        (projStd (projU (GenX.xin X (GenX.resGen mat tr X k p.1)) SU) *ᵥ p.2) i) := by
  rw [resGen_succ_row, initCol_snocCol, resGen_snocCol_good hSX hSU hp hg i]
  simp only [unitFun, condWeight, hp, ↓reduceIte, mulVec, dotProduct, mul_comm]

variable (hX : GenX.Meas X)
include hX

lemma measurable_condF {F : (Fin (k + 1) → ℝ) → ℝ} (hF : Measurable F) (i : Fin n) :
    Measurable fun q : (Fin n → Fin k → ℝ) × ℝ => condF mat tr X SX SU F q.1 i q.2 :=
  hF.comp ((measurable_snoc k).comp ((((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr X hX k)).comp
    measurable_fst).prodMk (((measurable_condMean SX SU hX i).comp measurable_fst).add
      (((measurable_condScale SU hX i).comp measurable_fst).mul measurable_snd))))

omit hX in
lemma measurable_condF_left {F : (Fin (k + 1) → ℝ) → ℝ} (hF : Measurable F) (f : Fin n → Fin k → ℝ) (i : Fin n) :
    Measurable (condF mat tr X SX SU F f i) :=
  hF.comp ((measurable_snoc k).comp (measurable_const.prodMk (measurable_const.add
    (measurable_const.mul measurable_id))))

lemma measurable_condK {F : (Fin (k + 1) → ℝ) → ℝ} (hF : Measurable F) (i : Fin n) :
    Measurable fun f => condK mat tr X SX SU F f i :=
  (measurable_condF hX hF i).stronglyMeasurable.integral_prod_right'.measurable

/-- **The conditional fluctuation** on the first r rows: on a measurable set S of good prefixes with
    leverages ≤ ½ and window-average moment of order 4s + 4 of the new-coordinate tests ≤ M,
    P(S, |winAvg_r (F(row_i) − K_i)| ≥ η) ≤ 𝒢(s, M, η)/rˢ. -/
theorem cond_fluct_le {S : Set (Fin n → Fin k → ℝ)} {r : ℕ} (hS : MeasurableSet S)
    (hSX : ∀ j ∈ SX, j < k ∧ cls mat tr j = cls mat tr k)
    (hSU : ∀ t ∈ SU, t < k ∧ cls mat tr t = oppClass mat tr k)
    (hgood : ∀ f ∈ S, GoodPrefix (k := k) mat tr X SX SU f)
    (hlev : ∀ f ∈ S, ∀ i, projU (GenX.xin X (GenX.resGen mat tr X k f)) SU i i ≤ 1 / 2)
    {F : (Fin (k + 1) → ℝ) → ℝ} (hF : Measurable F) (s : ℕ)
    (hm : ∀ f ∈ S, ∀ i : Fin n, (i : ℕ) < r → MemLp (condF mat tr X SX SU F f i) (4 * s + 4 : ℕ) (gaussianReal 0 1))
    {Mb η : ℝ}
    (hη : 0 < η) (hr : r ≤ n)
    (hM : ∀ f ∈ S, winAvg r (fun i => ∫ z, |condF mat tr X SX SU F f i z| ^ (4 * s + 4) ∂gaussianReal 0 1) ≤ Mb) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S ∩ {E | η ≤ |winAvg r fun i =>
      F (GenX.resGen mat tr X (k + 1) E i) - condK mat tr X SX SU F (initCol E) i|}) ≤
      ENNReal.ofReal (concG s Mb η / r ^ s) := by
  have hT : MeasurableSet (initCol ⁻¹' S ∩ {E | η ≤ |winAvg r fun i =>
      F (GenX.resGen mat tr X (k + 1) E i) - condK mat tr X SX SU F (initCol E) i|}) :=
    ((measurable_initCol n k) hS).inter (measurableSet_le measurable_const (measurable_winAvg r fun i =>
      (hF.comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr X hX (k + 1)))).sub
        ((measurable_condK hX hF i).comp (measurable_initCol n k))).abs)
  rw [weightLaw_eq_snocCol, Measure.map_apply (measurable_snocCol n k) hT,
    Measure.prod_apply ((measurable_snocCol n k) hT)]
  refine (lintegral_mono fun f => ?_).trans_eq (by rw [lintegral_const, measure_univ, mul_one])
  by_cases hf : f ∈ S
  · obtain ⟨-, -, -, hD, -, -⟩ := hgood f hf
    -- the rows beyond the window are replaced by 0, which the window average does not read
    set g : Fin n → ℝ → ℝ := fun i z => if (i : ℕ) < r then condF mat tr X SX SU F f i z else 0
    have hg : ∀ i : Fin n, (i : ℕ) < r → g i = condF mat tr X SX SU F f i := fun i hi => funext fun z => by simp [g, hi]
    refine (measure_mono fun e he => ?_).trans (stdPi_projected_le (g := g) (projU_transpose _ _)
      (projU_mul_self _ _ hD) (hlev f hf) s (fun i => Measurable.ite (MeasurableSet.const _)
        (measurable_condF_left hF f i) measurable_const) (fun i => ?_) hη hr
      ((winAvg_congr r fun i hi => by rw [hg i hi]).trans_le (hM f hf)))
    · simp only [Set.mem_preimage, Set.mem_inter_iff, Set.mem_ofPred_eq, initCol_snocCol] at he ⊢
      rw [winAvg_congr r fun i hi => by rw [hg i hi]]
      simpa only [resGen_snocCol_row (p := (f, e)) hSX hSU hf (hgood f hf), condK, condF] using he.2
    · by_cases hi : (i : ℕ) < r
      · rw [hg i hi]
        exact hm f hf i hi
      · simp only [g, hi, ite_false]
        exact MemLp.zero
  · refine le_of_eq_of_le (measure_mono_null (fun e he => ?_) measure_empty) bot_le
    simp only [Set.mem_preimage, Set.mem_inter_iff, initCol_snocCol] at he
    exact absurd he.1 hf

end TensorEngine.Programs.Measurable
