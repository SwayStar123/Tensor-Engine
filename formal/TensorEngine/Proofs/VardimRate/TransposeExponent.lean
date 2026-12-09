/- Pieces of the sharp transpose exponent for VarDim NETSOR⊤ PL programs (gap G9, P445).
   β* = min(1, (p+1)^{-⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D-1)/2⌋})) uses two facts proved here: the spike degrees of the
   conditioned row maps grow by p + 1 only once per two MatMuls (`spikeDegree_le`), and the refocusing round trip A Aᵀ
   keeps half of a spike with probability bounded below with no bulk control (`aat_row_eq`, `reflection_half`,
   `gaussian_sqnorm_half`). -/
import Mathlib.Data.Matrix.Mul
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import Mathlib.MeasureTheory.Function.LpSeminorm.TriangleInequality
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Variance

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimRate

private lemma integral_pow_four_gaussianReal_zero (v : NNReal) :
    ∫ x, x ^ 4 ∂gaussianReal 0 v = 3 * (v : ℝ) ^ 2 := by
  have h0_mem : (0 : ℝ) ∈ interior (integrableExpSet (fun x : ℝ => x) (gaussianReal 0 v)) := by
    rw [integrableExpSet_fun_id_gaussianReal, interior_univ]
    exact Set.mem_univ 0
  have hm : ∫ x, x ^ 4 ∂gaussianReal 0 v =
      iteratedDeriv 4 (mgf (fun x : ℝ => x) (gaussianReal 0 v)) 0 :=
    (iteratedDeriv_mgf_zero h0_mem 4).symm
  rw [hm, mgf_fun_id_gaussianReal]
  simp only [zero_mul, zero_add]
  set w : ℝ := (v : ℝ)
  set E : ℝ → ℝ := fun t => Real.exp (w * t ^ 2 / 2)
  have hE : ∀ t, HasDerivAt E (w * t * E t) t := by
    intro t
    have h : HasDerivAt (fun t => w * t ^ 2 / 2) (w * t) t := by
      have h0 := ((hasDerivAt_pow 2 t).const_mul w).div_const 2
      refine h0.congr_deriv ?_
      rw [show (2 : ℕ) - 1 = 1 from rfl, pow_one, Nat.cast_two]
      ring
    exact h.exp.congr_deriv (mul_comm (E t) (w * t))
  have d1 : deriv E = fun t => w * t * E t := funext fun t => (hE t).deriv
  have h2 : ∀ t, HasDerivAt (fun t => w * t * E t) ((w + w ^ 2 * t ^ 2) * E t) t := by
    intro t
    have h0 := ((hasDerivAt_id' t).const_mul w).fun_mul (hE t)
    refine h0.congr_deriv ?_
    ring
  have d2 : deriv (fun t => w * t * E t) = fun t => (w + w ^ 2 * t ^ 2) * E t :=
    funext fun t => (h2 t).deriv
  have h3 : ∀ t, HasDerivAt (fun t => (w + w ^ 2 * t ^ 2) * E t)
      ((3 * w ^ 2 * t + w ^ 3 * t ^ 3) * E t) t := by
    intro t
    have hp : HasDerivAt (fun t => w + w ^ 2 * t ^ 2) (w ^ 2 * (2 * t)) t := by
      have h0 := ((hasDerivAt_pow 2 t).const_mul (w ^ 2)).const_add w
      refine h0.congr_deriv ?_
      rw [show (2 : ℕ) - 1 = 1 from rfl, pow_one, Nat.cast_two]
    refine (hp.fun_mul (hE t)).congr_deriv ?_
    ring
  have d3 : deriv (fun t => (w + w ^ 2 * t ^ 2) * E t) =
      fun t => (3 * w ^ 2 * t + w ^ 3 * t ^ 3) * E t := funext fun t => (h3 t).deriv
  have h4 : HasDerivAt (fun t => (3 * w ^ 2 * t + w ^ 3 * t ^ 3) * E t) (3 * w ^ 2) 0 := by
    have hp : HasDerivAt (fun t => 3 * w ^ 2 * t + w ^ 3 * t ^ 3)
        (3 * w ^ 2 * 1 + w ^ 3 * (((3 : ℕ) : ℝ) * (0 : ℝ) ^ (3 - 1))) 0 :=
      ((hasDerivAt_id' 0).const_mul (3 * w ^ 2)).add ((hasDerivAt_pow 3 0).const_mul (w ^ 3))
    have hE0 : E 0 = 1 := by
      change Real.exp (w * (0 : ℝ) ^ 2 / 2) = 1
      rw [zero_pow two_ne_zero, mul_zero, zero_div, Real.exp_zero]
    refine (hp.fun_mul (hE 0)).congr_deriv ?_
    rw [hE0, show (3 : ℕ) - 1 = 2 from rfl, Nat.cast_three]
    ring
  rw [iteratedDeriv_succ', iteratedDeriv_succ', iteratedDeriv_succ', iteratedDeriv_one, d1, d2, d3]
  exact h4.deriv

private lemma memLp_sq_gaussianReal_zero (v : NNReal) :
    MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 v) := by
  have h4 : MemLp (id : ℝ → ℝ) 4 (gaussianReal 0 v) :=
    memLp_id_gaussianReal' 4 ENNReal.ofNat_ne_top
  have hht : ENNReal.HolderTriple 4 4 2 := ⟨by
    have h4eq : (4 : ENNReal) = 2 * 2 := by
      rw [two_mul, two_add_two_eq_four]
    rw [← two_mul, h4eq, ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top),
      ← mul_assoc, ENNReal.mul_inv_cancel two_ne_zero ENNReal.ofNat_ne_top, one_mul]⟩
  have hmul : MemLp ((id : ℝ → ℝ) * (id : ℝ → ℝ)) 2 (gaussianReal 0 v) :=
    h4.mul h4 (r := 2) (hpqr := hht)
  have hsq : (fun x : ℝ => x ^ 2) = (id : ℝ → ℝ) * (id : ℝ → ℝ) := funext fun x => pow_two x
  rw [hsq]
  exact hmul

private lemma integral_sq_gaussianReal_zero (v : NNReal) :
    ∫ x, x ^ 2 ∂gaussianReal 0 v = (v : ℝ) := by
  have h := variance_eq_integral (X := fun x : ℝ => x) (μ := gaussianReal 0 v)
    measurable_id'.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  simp only [sub_zero] at h
  exact h.symm

private lemma variance_sq_gaussianReal_zero (v : NNReal) :
    variance (fun x : ℝ => x ^ 2) (gaussianReal 0 v) = 2 * (v : ℝ) ^ 2 := by
  rw [variance_eq_sub (memLp_sq_gaussianReal_zero v)]
  have h4 : (∫ x, ((fun x : ℝ => x ^ 2) ^ 2) x ∂gaussianReal 0 v) = 3 * (v : ℝ) ^ 2 := by
    rw [← integral_pow_four_gaussianReal_zero v]
    congr 1
    funext x
    change (x ^ 2) ^ 2 = x ^ 4
    ring
  rw [h4, integral_sq_gaussianReal_zero v]
  ring

/-- Spike-degree bound (P445, (2.2)). MatMul t refocuses the H-vars h^{r-1} of the earlier steps r ∈ `refocus t`
    (same matrix, opposite orientation); h^t reads the G-vars g^r, r ∈ `reads t`. A G-var's degree is at most
    max(1, refocused H-var degrees) and an H-var's at most (p + 1) times the largest degree it reads; then g^t has
    degree at most (p+1)^{⌊(t-1)/2⌋} and h^t at most (p+1)^{⌊(t+1)/2⌋}. -/
theorem spikeDegree_le (p : ℕ) (refocus reads : ℕ → Finset ℕ) (dg dh : ℕ → ℕ)
    (hrefocus : ∀ t r, r ∈ refocus t → 1 ≤ r ∧ r < t) (hreads : ∀ t r, r ∈ reads t → 1 ≤ r ∧ r ≤ t)
    (h0 : dh 0 = 0) (hg : ∀ t, 1 ≤ t → dg t ≤ max 1 ((refocus t).sup fun r => dh (r - 1)))
    (hh : ∀ t, 1 ≤ t → dh t ≤ (p + 1) * (reads t).sup dg) :
    ∀ t, 1 ≤ t → dg t ≤ (p + 1) ^ ((t - 1) / 2) ∧ dh t ≤ (p + 1) ^ ((t + 1) / 2) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht
    have hdg : dg t ≤ (p + 1) ^ ((t - 1) / 2) := by
      refine le_trans (hg t ht) (max_le ?_ ?_)
      · exact Nat.one_le_pow' ((t - 1) / 2) p
      · refine Finset.sup_le fun r hr => ?_
        obtain ⟨hr1, hrt⟩ := hrefocus t r hr
        rcases eq_or_lt_of_le hr1 with rfl | hr2
        · rw [Nat.sub_self, h0]
          exact Nat.zero_le _
        · have hr1_pos : 1 ≤ r - 1 := by omega
          have hr1_lt : r - 1 < t := by omega
          have hih := (ih (r - 1) hr1_lt hr1_pos).2
          have hdiv : (r - 1 + 1) / 2 ≤ (t - 1) / 2 := by omega
          exact le_trans hih (Nat.pow_le_pow_right (Nat.succ_pos p) hdiv)
    have hdh : dh t ≤ (p + 1) ^ ((t + 1) / 2) := by
      have hsup : (reads t).sup dg ≤ (p + 1) ^ ((t - 1) / 2) := by
        refine Finset.sup_le fun r hr => ?_
        obtain ⟨hr1, hrt⟩ := hreads t r hr
        rcases eq_or_lt_of_le hrt with rfl | hlt
        · exact hdg
        · have hih := (ih r hlt hr1).1
          have hdiv : (r - 1) / 2 ≤ (t - 1) / 2 := by omega
          exact le_trans hih (Nat.pow_le_pow_right (Nat.succ_pos p) hdiv)
      have hexp : (t - 1) / 2 + 1 = (t + 1) / 2 := by omega
      calc dh t
          ≤ (p + 1) * (reads t).sup dg := hh t ht
        _ ≤ (p + 1) * (p + 1) ^ ((t - 1) / 2) := Nat.mul_le_mul_left (p + 1) hsup
        _ = (p + 1) ^ ((t - 1) / 2 + 1) := (pow_succ' (p + 1) ((t - 1) / 2)).symm
        _ = (p + 1) ^ ((t + 1) / 2) := by rw [hexp]
    exact ⟨hdg, hdh⟩

/-- Row 1 of A Aᵀ h (P444 Thm 1.7, P445 (3.1)): ‖v‖² h₁ + ⟨v, w⟩ with v the first row of A and w the image under Aᵀ
    of h restricted to the other rows. -/
theorem aat_row_eq {n m : ℕ} (A : Matrix (Fin (n + 1)) (Fin m) ℝ) (h : Fin (n + 1) → ℝ) :
    (A * A.transpose).mulVec h 0 =
      (∑ j, A 0 j ^ 2) * h 0 + ∑ j, A 0 j * ∑ i ∈ Finset.univ.erase 0, A i j * h i := by
  have hsplit : ∀ j : Fin m,
      ∑ i : Fin (n + 1), A 0 j * A i j * h i =
        A 0 j ^ 2 * h 0 + A 0 j * ∑ i ∈ Finset.univ.erase 0, A i j * h i := by
    intro j
    rw [← Finset.add_sum_erase Finset.univ (fun i => A 0 j * A i j * h i) (Finset.mem_univ 0),
      Finset.mul_sum]
    congr 1
    · ring
    · refine Finset.sum_congr rfl fun i _ => ?_
      ring
  rw [Matrix.mulVec_apply_eq_sum]
  simp_rw [Matrix.mul_apply, Matrix.transpose_apply, Finset.sum_mul]
  rw [Finset.sum_comm]
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul]

/-- Reflection lemma (P445 (3.1)): if v has a sign-symmetric law and is independent of Y, then ⟨v, f Y⟩ ≥ 0 on at
    least half of the event {Y ∈ B, ‖v‖² ≥ a}. -/
theorem reflection_half {Ω β : Type*} [MeasurableSpace Ω] [MeasurableSpace β] (P : Measure Ω)
    [IsProbabilityMeasure P] {N : ℕ} {v : Ω → Fin N → ℝ} {Y : Ω → β} {f : β → Fin N → ℝ} {B : Set β}
    (hv : Measurable v) (hY : Measurable Y) (hf : Measurable f) (hB : MeasurableSet B)
    (hind : IndepFun v Y P) (hsymm : P.map (fun ω => -v ω) = P.map v) (a : ℝ) :
    P {ω | Y ω ∈ B ∧ a ≤ ∑ i, v ω i ^ 2} ≤
      2 * P {ω | Y ω ∈ B ∧ 0 ≤ ∑ i, v ω i * f (Y ω) i ∧ a ≤ ∑ i, v ω i ^ 2} := by
  set S : Set ((Fin N → ℝ) × β) :=
    {p | p.2 ∈ B ∧ 0 ≤ ∑ i, p.1 i * f p.2 i ∧ a ≤ ∑ i, p.1 i ^ 2}
  set Epos : Set Ω := {ω | Y ω ∈ B ∧ 0 ≤ ∑ i, v ω i * f (Y ω) i ∧ a ≤ ∑ i, v ω i ^ 2}
  set Eneg : Set Ω := {ω | Y ω ∈ B ∧ ∑ i, v ω i * f (Y ω) i ≤ 0 ∧ a ≤ ∑ i, v ω i ^ 2}
  have hdot : Measurable fun p : (Fin N → ℝ) × β => ∑ i, p.1 i * f p.2 i :=
    Finset.measurable_sum Finset.univ fun i _ =>
      ((measurable_pi_apply i).comp measurable_fst).mul
        ((measurable_pi_apply i).comp (hf.comp measurable_snd))
  have hnorm : Measurable fun p : (Fin N → ℝ) × β => ∑ i, p.1 i ^ 2 :=
    Finset.measurable_sum Finset.univ fun i _ =>
      ((measurable_pi_apply i).comp measurable_fst).pow_const 2
  have hS1 : MeasurableSet {p : (Fin N → ℝ) × β | p.2 ∈ B} := measurable_snd hB
  have hS2 : MeasurableSet {p : (Fin N → ℝ) × β | (0 : ℝ) ≤ ∑ i, p.1 i * f p.2 i} :=
    measurableSet_le measurable_const hdot
  have hS3 : MeasurableSet {p : (Fin N → ℝ) × β | a ≤ ∑ i, p.1 i ^ 2} :=
    measurableSet_le measurable_const hnorm
  have hS : MeasurableSet S := hS1.inter (hS2.inter hS3)
  have hv_neg : Measurable fun ω => -v ω := measurable_neg.comp hv
  have hind_neg : IndepFun (fun ω => -v ω) Y P :=
    hind.comp measurable_neg measurable_id
  have hmap_pos : P.map (fun ω => (v ω, Y ω)) = (P.map v).prod (P.map Y) :=
    hind.map_prod_eq_prod_map_map hv.aemeasurable hY.aemeasurable
  have hmap_neg : P.map (fun ω => (-v ω, Y ω)) = (P.map (fun ω => -v ω)).prod (P.map Y) :=
    hind_neg.map_prod_eq_prod_map_map hv_neg.aemeasurable hY.aemeasurable
  have hmap_eq : P.map (fun ω => (-v ω, Y ω)) = P.map (fun ω => (v ω, Y ω)) := by
    rw [hmap_neg, hsymm, hmap_pos]
  have hpre_pos : (fun ω => (v ω, Y ω)) ⁻¹' S = Epos := rfl
  have hpre_neg : (fun ω => (-v ω, Y ω)) ⁻¹' S = Eneg := by
    ext ω
    change (Y ω ∈ B ∧ 0 ≤ ∑ i, (-v ω) i * f (Y ω) i ∧ a ≤ ∑ i, (-v ω) i ^ 2) ↔
      (Y ω ∈ B ∧ ∑ i, v ω i * f (Y ω) i ≤ 0 ∧ a ≤ ∑ i, v ω i ^ 2)
    have h1 : ∑ i, (-v ω) i * f (Y ω) i = -(∑ i, v ω i * f (Y ω) i) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      change -(v ω i) * f (Y ω) i = -(v ω i * f (Y ω) i)
      ring
    have h2 : ∑ i, (-v ω) i ^ 2 = ∑ i, v ω i ^ 2 := by
      refine Finset.sum_congr rfl fun i _ => ?_
      change (-(v ω i)) ^ 2 = v ω i ^ 2
      ring
    rw [h1, h2, neg_nonneg]
  have hEeq : P Eneg = P Epos := by
    rw [← hpre_neg, ← hpre_pos, ← Measure.map_apply (hv_neg.prodMk hY) hS,
      ← Measure.map_apply (hv.prodMk hY) hS, hmap_eq]
  have hsub : {ω | Y ω ∈ B ∧ a ≤ ∑ i, v ω i ^ 2} ⊆ Epos ∪ Eneg := by
    intro ω ⟨hωB, hωa⟩
    rcases le_total (0 : ℝ) (∑ i, v ω i * f (Y ω) i) with hpos | hneg
    · exact Or.inl ⟨hωB, hpos, hωa⟩
    · exact Or.inr ⟨hωB, hneg, hωa⟩
  calc P {ω | Y ω ∈ B ∧ a ≤ ∑ i, v ω i ^ 2}
      ≤ P (Epos ∪ Eneg) := measure_mono hsub
    _ ≤ P Epos + P Eneg := measure_union_le Epos Eneg
    _ = P Epos + P Epos := by rw [hEeq]
    _ = 2 * P Epos := (two_mul (P Epos)).symm

/-- A row of an N(0, 1/N) matrix has squared norm at least 1/2 with probability at least 1/2 once N ≥ 16
    (Chebyshev: the squared norm has mean 1 and variance 2/N). -/
theorem gaussian_sqnorm_half {N : ℕ} (hN : 16 ≤ N) :
    1 / 2 ≤ (Measure.pi fun _ : Fin N => gaussianReal 0 (1 / N : NNReal)) {x | 1 / 2 ≤ ∑ i, x i ^ 2} := by
  set v : NNReal := (1 / N : NNReal)
  set μ : Measure (Fin N → ℝ) := Measure.pi fun _ : Fin N => gaussianReal 0 v
  set S : (Fin N → ℝ) → ℝ := ∑ i : Fin N, fun x : Fin N → ℝ => x i ^ 2
  have hv_coe : (v : ℝ) = 1 / (N : ℝ) := by
    simp only [v, NNReal.coe_div, NNReal.coe_one, NNReal.coe_natCast]
  have hN_pos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast (by omega : 0 < N)
  have hN_ne : (N : ℝ) ≠ 0 := ne_of_gt hN_pos
  have hN_ge : (16 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  have hN_mul_inv : (N : ℝ) * (1 / (N : ℝ)) = 1 := by
    rw [div_eq_mul_inv, one_mul, mul_inv_cancel₀ hN_ne]
  have hS_apply : ∀ x : Fin N → ℝ, S x = ∑ i : Fin N, x i ^ 2 := fun x =>
    Finset.sum_apply x Finset.univ (fun i (y : Fin N → ℝ) => y i ^ 2)
  have hcoord : ∀ i : Fin N, MemLp (fun x : Fin N → ℝ => x i ^ 2) 2 μ := fun i =>
    (memLp_sq_gaussianReal_zero v).comp_measurePreserving
      (measurePreserving_eval (fun _ : Fin N => gaussianReal 0 v) i)
  have hS_L2 : MemLp S 2 μ := memLp_finsetSum' Finset.univ fun i _ => hcoord i
  have hS_mean : μ[S] = 1 := by
    show (∫ x, S x ∂μ) = 1
    have h1 : (∫ x, S x ∂μ) = ∫ x, ∑ i : Fin N, x i ^ 2 ∂μ := by
      congr 1
      funext x
      exact hS_apply x
    rw [h1, integral_finsetSum Finset.univ fun i _ => (hcoord i).integrable one_le_two]
    have hi : ∀ i : Fin N, (∫ x : Fin N → ℝ, x i ^ 2 ∂μ) = (v : ℝ) := fun i =>
      (integral_comp_eval (μ := fun _ : Fin N => gaussianReal 0 v) (i := i)
        (memLp_sq_gaussianReal_zero v).aestronglyMeasurable).trans (integral_sq_gaussianReal_zero v)
    simp_rw [hi]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hv_coe, hN_mul_inv]
  have hS_var : variance S μ = 2 / (N : ℝ) := by
    have hvar := variance_sum_pi (μ := fun _ : Fin N => gaussianReal 0 v)
      (X := fun (_ : Fin N) (x : ℝ) => x ^ 2) (fun _ => memLp_sq_gaussianReal_zero v)
    change variance S μ = ∑ _ : Fin N, variance (fun x : ℝ => x ^ 2) (gaussianReal 0 v) at hvar
    rw [hvar]
    simp_rw [variance_sq_gaussianReal_zero v]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hv_coe]
    calc (N : ℝ) * (2 * (1 / (N : ℝ)) ^ 2)
        = 2 * ((N : ℝ) * (1 / (N : ℝ))) / (N : ℝ) := by ring
      _ = 2 * 1 / (N : ℝ) := by rw [hN_mul_inv]
      _ = 2 / (N : ℝ) := by ring
  have hcheb : μ {x | (1 / 2 : ℝ) ≤ |S x - 1|} ≤ ENNReal.ofReal ((2 / (N : ℝ)) / (1 / 2 : ℝ) ^ 2) := by
    have h := meas_ge_le_variance_div_sq hS_L2 (by norm_num : (0 : ℝ) < 1 / 2)
    rw [hS_mean, hS_var] at h
    exact h
  have hbound_real : (2 / (N : ℝ)) / (1 / 2 : ℝ) ^ 2 ≤ 1 / 2 := by
    rw [div_le_iff₀ (by norm_num : (0 : ℝ) < (1 / 2 : ℝ) ^ 2), div_le_iff₀ hN_pos]
    have hcoeff : (1 / 2 : ℝ) * (1 / 2 : ℝ) ^ 2 = 1 / 8 := by norm_num
    rw [hcoeff]
    linarith
  have hbound : ENNReal.ofReal ((2 / (N : ℝ)) / (1 / 2 : ℝ) ^ 2) ≤ (1 / 2 : ENNReal) := by
    refine (ENNReal.ofReal_le_ofReal hbound_real).trans_eq ?_
    rw [ENNReal.ofReal_div_of_pos (by norm_num : (0 : ℝ) < 2), ENNReal.ofReal_one, ENNReal.ofReal_ofNat]
  set A : Set (Fin N → ℝ) := {x | (1 / 2 : ℝ) ≤ ∑ i, x i ^ 2}
  have hA_meas : MeasurableSet A :=
    measurableSet_le measurable_const
      (Finset.measurable_sum Finset.univ fun i _ => (measurable_pi_apply i).pow_const 2)
  have hcompl_sub : Aᶜ ⊆ {x | (1 / 2 : ℝ) ≤ |S x - 1|} := by
    intro x hx
    change ¬ ((1 / 2 : ℝ) ≤ ∑ i : Fin N, x i ^ 2) at hx
    change (1 / 2 : ℝ) ≤ |S x - 1|
    rw [hS_apply x]
    have hlt : ∑ i : Fin N, x i ^ 2 < 1 / 2 := not_le.mp hx
    have hneg : (1 / 2 : ℝ) ≤ -((∑ i : Fin N, x i ^ 2) - 1) := by linarith
    exact hneg.trans (neg_le_abs _)
  have hcompl : μ Aᶜ ≤ (1 / 2 : ENNReal) :=
    (measure_mono hcompl_sub).trans (hcheb.trans hbound)
  have hsum : μ A + μ Aᶜ = 1 := prob_add_prob_compl hA_meas
  have hhalf_ne_top : (1 / 2 : ENNReal) ≠ ⊤ := ENNReal.div_ne_top ENNReal.one_ne_top two_ne_zero
  have hle : (1 / 2 : ENNReal) + (1 / 2 : ENNReal) ≤ μ A + (1 / 2 : ENNReal) := by
    calc (1 / 2 : ENNReal) + (1 / 2 : ENNReal)
        = 1 := ENNReal.add_halves 1
      _ = μ A + μ Aᶜ := hsum.symm
      _ ≤ μ A + (1 / 2 : ENNReal) := add_le_add_right hcompl (μ A)
  exact ENNReal.le_of_add_le_add_right hhalf_ne_top hle

end TensorEngine.VardimRate
