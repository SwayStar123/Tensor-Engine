/- Leave-two-out by block sign flips, with the Cauchy–Schwarz inequalities in L² it rests on (`integral_crossN_le`,
   `integral_mul_le_sqrt`): tools of the α = 1 depth limit (`Limit.lean`). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.Proofs.DepthRay.Basic
import TensorEngine.Proofs.ResidualLimit.OneStep

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Rules.TrainedDeep (crossN)

section Flip

/-! ### Leave-two-out by sign flips

The one-step noise sums Σ_l N_l are not martingales (N_l's coefficients see later blocks through the backward pass).
If each N_l is within d (in L²) of an approximant P_lm that is odd under the flip σ_l of block l, with P_ml invariant
under σ_l, the cross terms are E⟨N_l, N_m⟩ ≤ 2ad (`flip_sum_ms`). -/

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {n : ℕ}

open Programs.Stab (ms)

/-- Every coordinate is in L². -/
def L2v (μ : Measure Ω) (X : Ω → Fin n → ℝ) : Prop := ∀ i, MemLp (fun ω => X ω i) 2 μ

lemma L2v.crossN_integrable {X Y : Ω → Fin n → ℝ} (hX : L2v μ X) (hY : L2v μ Y) :
    Integrable (fun ω => crossN (X ω) (Y ω)) μ :=
  (integrable_finsetSum _ fun i _ => (hX i).integrable_mul (hY i)).div_const _

lemma L2v.ms_integrable {X : Ω → Fin n → ℝ} (hX : L2v μ X) : Integrable (fun ω => ms (X ω)) μ :=
  (integrable_finsetSum _ fun i _ => (hX i).integrable_sq).div_const _

lemma L2v.sub {X Y : Ω → Fin n → ℝ} (hX : L2v μ X) (hY : L2v μ Y) : L2v μ (fun ω => X ω - Y ω) :=
  fun i => (hX i).sub (hY i)

lemma ms_eq_crossN (x : Fin n → ℝ) : ms x = crossN x x := by
  simp [Programs.Stab.ms, crossN, sq]

/-- Cauchy–Schwarz in L²(μ; ℝⁿ): E⟨X, Y⟩_n ≤ a d when E ms X ≤ a² and E ms Y ≤ d². -/
lemma integral_crossN_le {X Y : Ω → Fin n → ℝ} (hX : L2v μ X) (hY : L2v μ Y) {a d : ℝ} (ha : 0 ≤ a) (hd : 0 ≤ d)
    (hXa : ∫ ω, ms (X ω) ∂μ ≤ a ^ 2) (hYd : ∫ ω, ms (Y ω) ∂μ ≤ d ^ 2) :
    ∫ ω, crossN (X ω) (Y ω) ∂μ ≤ a * d := by
  set p := ∫ ω, ms (X ω) ∂μ
  set q := ∫ ω, crossN (X ω) (Y ω) ∂μ
  set r := ∫ ω, ms (Y ω) ∂μ
  have hp : 0 ≤ p := integral_nonneg fun ω => Programs.ResNet.ms_nonneg' _
  have hr : 0 ≤ r := integral_nonneg fun ω => Programs.ResNet.ms_nonneg' _
  have hquad : ∀ t : ℝ, 0 ≤ r * (t * t) + (2 * q) * t + p := fun t => by
    have h0 : 0 ≤ ∫ ω, ms (fun i => X ω i + t * Y ω i) ∂μ :=
      integral_nonneg fun ω => Programs.ResNet.ms_nonneg' _
    have e : ∀ ω, ms (fun i => X ω i + t * Y ω i) = ms (X ω) + 2 * t * crossN (X ω) (Y ω) + t ^ 2 * ms (Y ω) :=
      fun ω => by
        simp only [ms_eq, Rules.TrainedDeep.ms_add_smul]
        ring
    simp_rw [e] at h0
    have i1 : Integrable (fun ω => ms (X ω) + 2 * t * crossN (X ω) (Y ω)) μ :=
      hX.ms_integrable.add ((hX.crossN_integrable hY).const_mul (2 * t))
    rw [integral_add i1 (hY.ms_integrable.const_mul _), integral_add hX.ms_integrable
      ((hX.crossN_integrable hY).const_mul _), integral_const_mul, integral_const_mul] at h0
    nlinarith
  have hdis := discrim_le_zero hquad
  unfold discrim at hdis
  have hpr : p * r ≤ a ^ 2 * d ^ 2 := mul_le_mul hXa hYd hr (sq_nonneg a)
  by_contra h
  push Not at h
  nlinarith [mul_nonneg ha hd]

/-- Cauchy–Schwarz in L²(μ) for scalars (`integral_crossN_le` at width 1). -/
lemma integral_mul_le_sqrt {f g : Ω → ℝ} (hf : MemLp f 2 μ) (hg : MemLp g 2 μ) :
    ∫ ω, f ω * g ω ∂μ ≤ Real.sqrt (∫ ω, f ω ^ 2 ∂μ) * Real.sqrt (∫ ω, g ω ^ 2 ∂μ) := by
  have h0f : 0 ≤ ∫ ω, f ω ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  have h0g : 0 ≤ ∫ ω, g ω ^ 2 ∂μ := integral_nonneg fun _ => sq_nonneg _
  have h := integral_crossN_le (n := 1) (X := fun ω _ => f ω) (Y := fun ω _ => g ω) (fun _ => hf) (fun _ => hg)
    (Real.sqrt_nonneg (∫ ω, f ω ^ 2 ∂μ)) (Real.sqrt_nonneg (∫ ω, g ω ^ 2 ∂μ))
    (by rw [Real.sq_sqrt h0f]; simp [Programs.Stab.ms]) (by rw [Real.sq_sqrt h0g]; simp [Programs.Stab.ms])
  simpa [crossN] using h

/-- A flip-odd inner product integrates to 0. -/
lemma integral_crossN_flip {σ : Ω → Ω} (hσ : MeasurePreserving σ μ μ) {X Y : Ω → Fin n → ℝ} (hX : L2v μ X)
    (hY : L2v μ Y) (h : ∀ ω, crossN (X (σ ω)) (Y (σ ω)) = -crossN (X ω) (Y ω)) :
    ∫ ω, crossN (X ω) (Y ω) ∂μ = 0 := by
  have h1 : ∫ ω, crossN (X ω) (Y ω) ∂μ = ∫ ω, crossN (X (σ ω)) (Y (σ ω)) ∂μ := by
    conv_lhs => rw [← hσ.map_eq]
    refine integral_map hσ.measurable.aemeasurable ?_
    rw [hσ.map_eq]
    exact (hX.crossN_integrable hY).aestronglyMeasurable
  simp_rw [h, integral_neg] at h1
  linarith

lemma ms_sum (j : ℕ) (v : ℕ → Fin n → ℝ) :
    ms (∑ l ∈ range j, v l) = ∑ l ∈ range j, ∑ m ∈ range j, crossN (v l) (v m) := by
  simp only [Programs.Stab.ms, crossN, Finset.sum_apply, sq, Finset.sum_mul_sum, ← Finset.sum_div]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun l _ => Finset.sum_comm

/-- **Leave-two-out second moment.** If E ms N_l ≤ a², and for l ≠ m an approximant P_lm with E ms P_lm ≤ a²,
    E ms(N_l − P_lm) ≤ d², P_lm odd under the measure-preserving flip σ_l and P_ml invariant under it, then
    E ms(Σ_{l<j} N_l) ≤ j a² + 2 j² a d. At α = 1 the noises have a = O(c) and d = O(c²), so the bound is O(1/L). -/
theorem flip_sum_ms (σ : ℕ → Ω → Ω) (hσ : ∀ l, MeasurePreserving (σ l) μ μ) (N : ℕ → Ω → Fin n → ℝ)
    (P : ℕ → ℕ → Ω → Fin n → ℝ) (hN : ∀ l, L2v μ (N l)) (hP : ∀ l m, L2v μ (P l m))
    (hodd : ∀ l m, l ≠ m → ∀ ω, P l m (σ l ω) = -P l m ω) (hinv : ∀ l m, l ≠ m → ∀ ω, P m l (σ l ω) = P m l ω)
    {a d : ℝ} (ha : 0 ≤ a) (hd : 0 ≤ d) (hNa : ∀ l, ∫ ω, ms (N l ω) ∂μ ≤ a ^ 2)
    (hPa : ∀ l m, l ≠ m → ∫ ω, ms (P l m ω) ∂μ ≤ a ^ 2)
    (hD : ∀ l m, l ≠ m → ∫ ω, ms (N l ω - P l m ω) ∂μ ≤ d ^ 2) (j : ℕ) :
    ∫ ω, ms (∑ l ∈ range j, N l ω) ∂μ ≤ j * a ^ 2 + 2 * j ^ 2 * (a * d) := by
  simp_rw [ms_sum]
  rw [integral_finsetSum _ fun l _ => integrable_finsetSum _ fun m _ => (hN l).crossN_integrable (hN m)]
  have hterm : ∀ l m, ∫ ω, crossN (N l ω) (N m ω) ∂μ ≤ (if l = m then a ^ 2 else 0) + 2 * (a * d) := by
    intro l m
    by_cases hlm : l = m
    · subst hlm
      simp only [↓reduceIte]
      simp_rw [← ms_eq_crossN]
      nlinarith [hNa l, mul_nonneg ha hd]
    · simp only [hlm, ↓reduceIte, zero_add]
      have hDl := (hN l).sub (hP l m)
      have hDm := (hN m).sub (hP m l)
      have e : ∀ ω, crossN (N l ω) (N m ω) = crossN (P l m ω) (P m l ω) + crossN (P l m ω) (N m ω - P m l ω)
          + crossN (N l ω - P l m ω) (N m ω) := fun ω => by
        simp only [crossN, Pi.sub_apply, ← add_div, ← Finset.sum_add_distrib]
        congr 1
        exact Finset.sum_congr rfl fun i _ => by ring
      simp_rw [e]
      have i1 : Integrable (fun ω => crossN (P l m ω) (P m l ω) + crossN (P l m ω) (N m ω - P m l ω)) μ :=
        ((hP l m).crossN_integrable (hP m l)).add ((hP l m).crossN_integrable hDm)
      rw [integral_add i1 (hDl.crossN_integrable (hN m)), integral_add ((hP l m).crossN_integrable (hP m l))
        ((hP l m).crossN_integrable hDm)]
      have h0 : ∫ ω, crossN (P l m ω) (P m l ω) ∂μ = 0 := integral_crossN_flip (hσ l) (hP l m) (hP m l) fun ω => by
        rw [hodd l m hlm, hinv l m hlm]
        simp [crossN, neg_div, Finset.sum_neg_distrib]
      have h1 := integral_crossN_le (hP l m) hDm ha hd (hPa l m hlm) (hD m l (Ne.symm hlm))
      have h2 := integral_crossN_le hDl (hN m) hd ha (hD l m hlm) (hNa m)
      linarith
  calc ∑ l ∈ range j, ∫ ω, ∑ m ∈ range j, crossN (N l ω) (N m ω) ∂μ
      = ∑ l ∈ range j, ∑ m ∈ range j, ∫ ω, crossN (N l ω) (N m ω) ∂μ :=
        Finset.sum_congr rfl fun l _ =>
          integral_finsetSum _ fun m _ => (hN l).crossN_integrable (hN m)
    _ ≤ ∑ l ∈ range j, ∑ m ∈ range j, ((if l = m then a ^ 2 else 0) + 2 * (a * d)) :=
        Finset.sum_le_sum fun l _ => Finset.sum_le_sum fun m _ => hterm l m
    _ = j * a ^ 2 + 2 * j ^ 2 * (a * d) := by
        simp only [Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_range, Finset.sum_const,
          Finset.card_range, nsmul_eq_mul]
        rw [Finset.sum_ite_of_true fun x hx => Finset.mem_range.1 hx]
        simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring
end Flip

section FlipBlk

open ProbabilityTheory
open Programs (Idx matsLaw)

variable {L n : ℕ}

/-- Negate block l of the family: σ_l preserves the Gaussian law (`flipBlk_mp`) and fixes every other block. -/
def flipBlk (l : ℕ) (Ws : Idx L n → ℝ) : Idx L n → ℝ := fun p => if (p.1 : ℕ) = l then -Ws p else Ws p

lemma flipBlk_mp (l : ℕ) : MeasurePreserving (flipBlk (L := L) (n := n) l) (matsLaw L n) (matsLaw L n) := by
  refine measurePreserving_pi (ι := Idx L n) (f := fun (p : Idx L n) (x : ℝ) => if (p.1 : ℕ) = l then -x else x)
    (fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1) fun p => ?_
  by_cases h : (p.1 : ℕ) = l
  · simp only [h, ↓reduceIte]
    exact ⟨measurable_neg, by rw [gaussianReal_map_neg, neg_zero]⟩
  · simp only [h, ↓reduceIte]
    exact MeasurePreserving.id _

lemma flipBlk_off {l : ℕ} (Ws : Idx L n → ℝ) {p : Idx L n} (h : (p.1 : ℕ) ≠ l) : flipBlk l Ws p = Ws p := by
  simp [flipBlk, h]

end FlipBlk

end TensorEngine.DepthRay
