/- Bounded moments in expectation, uniformly over a cube of initial scalars (P67 §7, the pointwise bound (42)): if
   φ, ψ are jointly pseudo-Lipschitz in (scalars, moments, row) (`JointPLS`), the program at every c with ‖c‖ ≤ R0 is
   a feedback PL program with constants and biases depending only on R0 (`feedbackPL_atS`), so P71 Prop 9's tables
   (`uniform_moments_family`) bound E (1/n) Σ_i ‖row_i‖^q uniformly in c and n (`integral_rowMom_unif`). -/
import TensorEngine.Proofs.Limits.PLMono
import TensorEngine.Proofs.Programs.NoRank.JointStab
import TensorEngine.Proofs.ProgramsAS.ScalarDefs
import TensorEngine.Proofs.VardimPL.Moments

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open ProgramsAS (atS joinS joinS_append JointPLS)
open Limits (PseudoLipschitz)
open VardimReal (sqSpec wd colMom)

/-- The sup norm of a row to the q is at most 1 plus the sum of the q-th powers of its entries. -/
lemma norm_pow_le_one_add {K : ℕ} (x : Fin K → ℝ) (q : ℕ) : ‖x‖ ^ q ≤ 1 + ∑ k, |x k| ^ q := by
  have hs : 0 ≤ ∑ k, |x k| ^ q := sum_nonneg fun _ _ => by positivity
  rcases isEmpty_or_nonempty (Fin K) with hK | hK
  · rw [show ‖x‖ = 0 by rw [Subsingleton.elim x 0, norm_zero]]
    linarith [pow_le_one₀ (le_refl (0 : ℝ)) zero_le_one (n := q)]
  · obtain ⟨k, hk⟩ := Finite.exists_max fun k => |x k|
    have hx : ‖x‖ ≤ |x k| := (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun j => by
      rw [Real.norm_eq_abs]
      exact hk j
    calc ‖x‖ ^ q ≤ |x k| ^ q := pow_le_pow_left₀ (norm_nonneg x) hx q
      _ ≤ ∑ j, |x j| ^ q := single_le_sum (f := fun j => |x j| ^ q) (fun _ _ => by positivity) (mem_univ k)
      _ ≤ 1 + ∑ j, |x j| ^ q := by linarith

section RowMoments

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Joint pseudo-Lipschitz regularity makes the square program a feedback PL program (common constants over the
    horizon). -/
theorem feedbackPL_sq (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) (K : ℕ) :
    ∃ L p, VardimReal.FeedbackPLProgram (sqSpec mat tr σ φ ψ) K L p := by
  choose Lφ pφ hLφ using hφ
  choose Lψ pψ hLψ using hψ
  have hL : ∀ k ∈ range K, 0 ≤ |σ k| * |Lφ k| + |Lψ k| := fun _ _ => by positivity
  have hle : ∀ k < K, |σ k| * |Lφ k| + |Lψ k| ≤ ∑ j ∈ range K, (|σ j| * |Lφ j| + |Lψ j|) := fun k hk =>
    single_le_sum hL (mem_range.2 hk)
  have hp : ∀ k < K, pφ k + pψ k ≤ ∑ j ∈ range K, (pφ j + pψ j) := fun k hk =>
    single_le_sum (f := fun j => pφ j + pψ j) (fun _ _ => Nat.zero_le _) (mem_range.2 hk)
  refine ⟨_, ∑ j ∈ range K, (pφ j + pψ j), ⟨sum_nonneg hL, fun k hk => ?_, fun b hb => ?_⟩⟩
  · exact ((hLφ k).const_mul (σ k)).mono ((abs_of_nonneg (by positivity)).le.trans
      ((le_add_of_nonneg_right (abs_nonneg _)).trans (hle k hk))) ((Nat.le_add_right _ _).trans (hp k hk))
  · exact (hLψ b).mono ((le_add_of_nonneg_left (by positivity)).trans (hle b hb))
      ((Nat.le_add_left _ _).trans (hp b hb))

/-- The row moment is at most 1 plus the column moments. -/
lemma rowMom_le {n K : ℕ} (hn : 1 ≤ n) (Ws : Idx M n → ℝ) (q : ℕ) :
    (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n ≤ 1 + ∑ k, colMom mat tr σ φ ψ n K Ws k q := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  calc (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n
      ≤ (∑ i, (1 + ∑ k, |GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i k| ^ q)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => norm_pow_le_one_add _ q) hn'.le
    _ = 1 + ∑ k, colMom mat tr σ φ ψ n K Ws k q := by
        rw [sum_add_distrib, sum_comm, add_div, sum_div]
        simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, colMom]
        rw [mul_one_div_cancel hn'.ne', sum_div]

/-- Integrating the column table bounds the empirical moment of the whole row. -/
theorem integral_rowMom_le (hφ : GenX.JointPL φ) (hψ : GenX.JointPL ψ) {K : ℕ} (Mb : ℕ → ℕ → ℝ)
    (hMb : ∀ (N : Unit → ℕ) (ν : ℝ), VardimReal.Balanced N 1 ν → ∀ k < K, ∀ q : ℕ,
      Integrable (fun W => VardimReal.empMoment (sqSpec mat tr σ φ ψ) N W k q)
          (VardimReal.law (sqSpec mat tr σ φ ψ) N) ∧
        ∫ W, VardimReal.empMoment (sqSpec mat tr σ φ ψ) N W k q ∂VardimReal.law (sqSpec mat tr σ φ ψ) N ≤ Mb k q)
    (q : ℕ) {n : ℕ} (hn : 1 ≤ n) :
    Integrable (fun Ws => (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n) (matsLaw M n) ∧
      ∫ Ws, (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n ∂matsLaw M n ≤ 1 + ∑ k : Fin K, Mb k q := by
  have hk : ∀ k : Fin K, Integrable (fun Ws => colMom mat tr σ φ ψ n K Ws k q) (matsLaw M n) ∧
      ∫ Ws, colMom mat tr σ φ ψ n K Ws k q ∂matsLaw M n ≤ Mb k q := fun k => by
    obtain ⟨hi, he⟩ := VardimReal.integral_empMoment mat tr σ φ ψ n k q
    obtain ⟨h1, h2⟩ := hMb (wd n) n (VardimReal.Balanced.const hn) k k.isLt q
    exact ⟨hi.1 h1, he ▸ h2⟩
  have hg : Integrable (fun Ws => 1 + ∑ k, colMom mat tr σ φ ψ n K Ws k q) (matsLaw M n) :=
    (integrable_const 1).add (integrable_finsetSum _ fun k _ => (hk k).1)
  have hm : Measurable fun Ws => (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n :=
    (measurable_sum _ fun i _ => ((measurable_pi_apply i).comp
      (GenX.measurable_gvarsTM mat tr σ (GenX.meas_xM σ hφ hψ) K)).norm.pow_const q).div_const _
  have hf : Integrable (fun Ws => (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i‖ ^ q) / n) (matsLaw M n) :=
    hg.mono' hm.aestronglyMeasurable (ae_of_all _ fun Ws => by
      rw [Real.norm_of_nonneg (by positivity)]
      exact rowMom_le mat tr σ φ ψ hn Ws q)
  refine ⟨hf, (integral_mono hf hg fun Ws => rowMom_le mat tr σ φ ψ hn Ws q).trans ?_⟩
  rw [integral_add (integrable_const 1) (integrable_finsetSum _ fun k _ => (hk k).1),
    integral_finsetSum _ fun k _ => (hk k).1]
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
  exact add_le_add le_rfl (sum_le_sum fun k _ => (hk k).2)

#print axioms integral_rowMom_le

end RowMoments

variable {r : ℕ}

/-- Fixing the scalars at c, ‖c‖ ≤ R0, keeps a joint pseudo-Lipschitz bound with a constant depending on R0. -/
lemma pl_atS {f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {k : ℕ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz (stacked (joinS f k)) L p) {R0 : ℝ} {c : Fin r → ℝ} (hc : ‖c‖ ≤ R0) :
    PseudoLipschitz (stacked (atS f c k)) (|L| * (2 + 4 * R0) ^ p * 2) p := fun v v' => by
  set m := fun b => v (Fin.castAdd k b)
  set u := fun j => v (Fin.natAdd k j)
  set m' := fun b => v' (Fin.castAdd k b)
  set u' := fun j => v' (Fin.natAdd k j)
  have hb := jointPL_bound hf (Fin.append c m) (Fin.append c m') u u'
  rw [joinS_append, joinS_append, append_sub, sub_self] at hb
  have h1 := Programs.norm_append_le c m
  have h2 := Programs.norm_append_le c m'
  have h3 := Programs.norm_append_le (0 : Fin r → ℝ) (m - m')
  have hm : ‖m‖ ≤ ‖v‖ := pi_norm_comp_le v _
  have hu : ‖u‖ ≤ ‖v‖ := pi_norm_comp_le v _
  have hm' : ‖m'‖ ≤ ‖v'‖ := pi_norm_comp_le v' _
  have hu' : ‖u'‖ ≤ ‖v'‖ := pi_norm_comp_le v' _
  have hdm : ‖m - m'‖ ≤ ‖v - v'‖ := pi_norm_comp_le (v - v') _
  have hdu : ‖u - u'‖ ≤ ‖v - v'‖ := pi_norm_comp_le (v - v') _
  have hR0 : 0 ≤ R0 := (norm_nonneg c).trans hc
  rw [norm_zero, zero_add] at h3
  have hS : 1 + ‖Fin.append c m‖ + ‖u‖ + ‖Fin.append c m'‖ + ‖u'‖ ≤ (2 + 4 * R0) * (1 + ‖v‖ + ‖v'‖) := by
    nlinarith [norm_nonneg v, norm_nonneg v']
  calc |stacked (atS f c k) v - stacked (atS f c k) v'|
      ≤ |L| * (1 + ‖Fin.append c m‖ + ‖u‖ + ‖Fin.append c m'‖ + ‖u'‖) ^ p * (‖Fin.append 0 (m - m')‖ + ‖u - u'‖) :=
        hb
    _ ≤ |L| * ((2 + 4 * R0) * (1 + ‖v‖ + ‖v'‖)) ^ p * (2 * ‖v - v'‖) := by
        gcongr
        linarith
    _ = |L| * (2 + 4 * R0) ^ p * 2 * (1 + ‖v‖ + ‖v'‖) ^ p * ‖v - v'‖ := by
        rw [mul_pow]
        ring

/-- The bias of the map at fixed scalars c, ‖c‖ ≤ R0. -/
lemma bias_atS_le {f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {k : ℕ} {L : ℝ} {p : ℕ}
    (hf : PseudoLipschitz (stacked (joinS f k)) L p) {R0 : ℝ} {c : Fin r → ℝ} (hc : ‖c‖ ≤ R0) :
    |atS f c k 0 0| ≤ |joinS f k 0 0| + |L| * (1 + R0) ^ p * R0 := by
  have hb := jointPL_bound hf (Fin.append c 0) 0 0 0
  rw [joinS_append, sub_zero, sub_self, norm_zero, add_zero, add_zero, add_zero] at hb
  have h1 : ‖(Fin.append c 0 : Fin (r + k) → ℝ)‖ ≤ R0 := by
    have := Programs.norm_append_le c (0 : Fin k → ℝ)
    rw [norm_zero, add_zero] at this
    exact this.trans hc
  have h2 : |atS f c k 0 0| ≤ |joinS f k 0 0| + |atS f c k 0 0 - joinS f k 0 0| := by
    have := abs_add_le (joinS f k 0 0) (atS f c k 0 0 - joinS f k 0 0)
    rwa [add_sub_cancel] at this
  have hR0 : 0 ≤ R0 := (norm_nonneg _).trans h1
  have h3 : |L| * (1 + ‖(Fin.append c 0 : Fin (r + k) → ℝ)‖ + ‖(0 : Fin (r + k) → ℝ)‖) ^ p
      * ‖(Fin.append c 0 : Fin (r + k) → ℝ)‖ ≤ |L| * (1 + R0) ^ p * R0 := by
    rw [norm_zero, add_zero]
    gcongr
  linarith

/-- Common joint pseudo-Lipschitz constants for the first K maps. -/
lemma jointPLS_uniform {f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : JointPLS f) (K : ℕ) :
    ∃ (L : ℝ) (p : ℕ), 0 ≤ L ∧ ∀ k < K, PseudoLipschitz (stacked (joinS f k)) L p := by
  choose Lf pf hLf using hf
  have hle : ∀ k < K, |Lf k| ≤ ∑ j ∈ range K, |Lf j| := fun k hk =>
    single_le_sum (f := fun j => |Lf j|) (fun _ _ => abs_nonneg _) (mem_range.2 hk)
  have hp : ∀ k < K, pf k ≤ ∑ j ∈ range K, pf j := fun k hk =>
    single_le_sum (f := pf) (fun _ _ => Nat.zero_le _) (mem_range.2 hk)
  exact ⟨_, _, sum_nonneg fun _ _ => abs_nonneg _, fun k hk => (hLf k).mono (hle k hk) (hp k hk)⟩

/-- The program at c is jointly pseudo-Lipschitz in (moments, row). -/
lemma jointPL_atS {f : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : JointPLS f)
    (c : Fin r → ℝ) : GenX.JointPL (atS f c) := fun k => by
  obtain ⟨L, p, h⟩ := hf k
  exact ⟨_, p, pl_atS h le_rfl⟩

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}

/-- **The programs at the scalars of a cube are feedback PL programs with common constants and biases.** -/
theorem feedbackPL_atS (hφ : JointPLS φ) (hψ : JointPLS ψ) (K : ℕ) {R0 : ℝ} (hR0 : 0 ≤ R0) :
    ∃ (L B : ℝ) (p : ℕ), ∀ c : Fin r → ℝ, ‖c‖ ≤ R0 →
      VardimReal.FeedbackPLProgram (sqSpec mat tr σ (atS φ c) (atS ψ c)) K L p ∧
        ∀ k < K, |σ k * atS φ c k 0 0| ≤ B ∧ |atS ψ c k 0 0| ≤ B := by
  obtain ⟨Lφ, pφ, hLφ, hφK⟩ := jointPLS_uniform hφ K
  obtain ⟨Lψ, pψ, hLψ, hψK⟩ := jointPLS_uniform hψ K
  set s := ∑ j ∈ range K, |σ j|
  have hs : ∀ k < K, |σ k| ≤ s := fun k hk =>
    single_le_sum (f := fun j => |σ j|) (fun _ _ => abs_nonneg _) (mem_range.2 hk)
  have hs0 : 0 ≤ s := sum_nonneg fun _ _ => abs_nonneg _
  set aφ := |Lφ| * (2 + 4 * R0) ^ pφ * 2
  set aψ := |Lψ| * (2 + 4 * R0) ^ pψ * 2
  have haφ : 0 ≤ aφ := mul_nonneg (mul_nonneg (abs_nonneg _) (pow_nonneg (by linarith) _)) zero_le_two
  have haψ : 0 ≤ aψ := mul_nonneg (mul_nonneg (abs_nonneg _) (pow_nonneg (by linarith) _)) zero_le_two
  set bφ := fun j => |joinS φ j 0 0| + |Lφ| * (1 + R0) ^ pφ * R0
  set bψ := fun j => |joinS ψ j 0 0| + |Lψ| * (1 + R0) ^ pψ * R0
  have hbφ : ∀ j, 0 ≤ bφ j := fun j =>
    add_nonneg (abs_nonneg _) (mul_nonneg (mul_nonneg (abs_nonneg _) (pow_nonneg (by linarith) _)) hR0)
  have hbψ : ∀ j, 0 ≤ bψ j := fun j =>
    add_nonneg (abs_nonneg _) (mul_nonneg (mul_nonneg (abs_nonneg _) (pow_nonneg (by linarith) _)) hR0)
  refine ⟨s * aφ + aψ, ∑ j ∈ range K, (|σ j| * bφ j + bψ j), pφ + pψ,
    fun c hc => ⟨⟨by positivity, fun k hk => ?_, fun b hb => ?_⟩, fun k hk => ?_⟩⟩
  · have hA : |σ k| * |aφ| ≤ s * aφ + aψ := by
      rw [abs_of_nonneg haφ]
      nlinarith [hs k hk]
    exact ((pl_atS (hφK k hk) hc).const_mul (σ k)).mono (by rwa [abs_of_nonneg (by positivity)])
      (Nat.le_add_right _ _)
  · have hA : |aψ| ≤ s * aφ + aψ := by
      rw [abs_of_nonneg haψ]
      nlinarith
    exact (pl_atS (hψK b hb) hc).mono hA (Nat.le_add_left _ _)
  · have hterm := single_le_sum (f := fun j => |σ j| * bφ j + bψ j)
      (fun j _ => add_nonneg (mul_nonneg (abs_nonneg _) (hbφ j)) (hbψ j)) (mem_range.2 hk)
    have h1 := bias_atS_le (hφK k hk) hc
    have h2 := bias_atS_le (hψK k hk) hc
    have h3 : |σ k| * |atS φ c k 0 0| ≤ |σ k| * bφ k := mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
    have h4 : 0 ≤ |σ k| * bφ k := mul_nonneg (abs_nonneg _) (hbφ k)
    rw [abs_mul]
    exact ⟨by linarith [hbψ k], by linarith⟩

/-- **Bounded moments in expectation, uniformly over a cube of scalars**: E (1/n) Σ_i ‖row_i‖^q ≤ B for every c with
‖c‖ ≤ R0 and every width n ≥ 1. -/
theorem integral_rowMom_unif (hφ : JointPLS φ) (hψ : JointPLS ψ) (K : ℕ) {R0 : ℝ} (hR0 : 0 ≤ R0) (q : ℕ) :
    ∃ B : ℝ, ∀ c : Fin r → ℝ, ‖c‖ ≤ R0 → ∀ n, 1 ≤ n →
      Integrable (fun Ws => (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ (atS φ c) (atS ψ c)) n K Ws i‖ ^ q) / n)
        (matsLaw M n) ∧
      ∫ Ws, (∑ i, ‖GenX.gvarsT mat tr (GenX.xM σ (atS φ c) (atS ψ c)) n K Ws i‖ ^ q) / n ∂matsLaw M n ≤ B := by
  obtain ⟨L, Bb, p, hP⟩ := feedbackPL_atS mat tr σ hφ hψ K hR0
  obtain ⟨Mv, Ms, hM⟩ := VardimReal.uniform_moments_family (C := Unit) (T := K) (L := L) (B := Bb) (R := 1)
    (p := p) M
  refine ⟨1 + ∑ k : Fin K, Mv k q, fun c hc n hn => ?_⟩
  exact integral_rowMom_le mat tr σ (atS φ c) (atS ψ c) (jointPL_atS hφ c) (jointPL_atS hψ c) Mv
    (fun N ν hB k hk q => (hM _ rfl (hP c hc).1 (hP c hc).2 N ν hB k hk q).1) q hn

#print axioms feedbackPL_atS
#print axioms integral_rowMom_unif

end TensorEngine.Programs.NoRank
