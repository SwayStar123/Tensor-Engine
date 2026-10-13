/- Round 3, composition: a pre-norm residual stream whose branch is a two-layer MLP, at init.

     x_0 = x0,  x_{l+1} = x_l + a · linear k2 V_l (act (linear k1 U_l (rmsnormGain eps γ x_l)))

   (width n, hidden width m). Hypotheses: the pairs (U_l, V_l) are mutually independent over l, U_l ⟂ V_l, rows
   with independent, L², mean-zero entries of second moment s1² (U) / s2² (V), act measurable with
   act(z)² ≤ C z². Proved: (U_l, V_l) ⟂ x_l (filtration), V_l ⟂ (x_l, U_l) (three pieces), the branch is
   uncorrelated with the stream, the hidden pre-activation's second moment, the exact one-step recursion
   E ms(x_{l+1}) = E ms(x_l) + a² k2² s2² Σ_j E act(h_j)², the depth bound, and (flip class, symmetric U, eps = 0,
   a.s. nonzero stream) the exact closed form. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Push
import TensorEngine.Proofs.Composition3.Layer

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace Comp3

open Ops

set_option linter.unusedSectionVars false

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- The MLP branch of the block, as executed. -/
noncomputable def mlpBranch {n m : ℕ} (k1 k2 eps γ : ℝ) (act : ℝ → ℝ) (u : Fin m → Fin n → ℝ)
    (v : Fin n → Fin m → ℝ) (y : Fin n → ℝ) : Fin n → ℝ :=
  Ops.linear k2 v (fun j => act (Ops.linear k1 u (Ops.rmsnormGain eps (fun _ => γ) y) j))

theorem measurable_mlpBranch_block (n m : ℕ) (a k1 k2 eps γ : ℝ) (act : ℝ → ℝ) (hact : Measurable act) :
    Measurable (fun q : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) =>
      fun i => Ops.residualAdd (q.1 i) (mlpBranch k1 k2 eps γ act q.2.1 q.2.2 q.1 i) a) := by
  have hG := measurable_rmsnormGain n eps γ
  have hGj : ∀ j, Measurable (fun q : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) =>
      Ops.rmsnormGain eps (fun _ => γ) q.1 j) := fun j => (measurable_pi_apply j).comp (hG.comp measurable_fst)
  have hh : ∀ j, Measurable (fun q : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) =>
      act ((∑ l, q.2.1 j l * Ops.rmsnormGain eps (fun _ => γ) q.1 l) * k1)) := by
    intro j
    refine hact.comp ((Finset.measurable_sum _ fun l _ => ?_).mul_const k1)
    have h1 : Measurable (fun q : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) => q.2.1 j l) := by
      fun_prop
    exact h1.mul (hGj l)
  refine Measurable.of_eval fun i => ?_
  simp only [mlpBranch, Ops.residualAdd, linear_apply]
  have h0 : Measurable (fun q : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) => q.1 i) := by
    fun_prop
  refine h0.add (Measurable.const_mul ?_ a)
  refine (Finset.measurable_sum _ fun j _ => ?_).mul_const k2
  have h1 : Measurable (fun q : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) => q.2.2 i j) := by
    fun_prop
  exact h1.mul (hh j)

/-- The pre-norm stream with an MLP branch at init. -/
theorem mlp_stream_init (n m : ℕ) (a k1 k2 s1 s2 eps γ C : ℝ) (act : ℝ → ℝ) (x0 : Fin n → ℝ)
    (U : ℕ → Ω → Fin m → Fin n → ℝ) (V : ℕ → Ω → Fin n → Fin m → ℝ) (x : ℕ → Ω → Fin n → ℝ)
    (heps : 0 ≤ eps) (hact : Measurable act) (hC : ∀ z, act z ^ 2 ≤ C * z ^ 2)
    (hUm : ∀ l, Measurable (U l)) (hVm : ∀ l, Measurable (V l))
    (hind : iIndepFun (fun l ω => (U l ω, V l ω))) (hUV : ∀ l, IndepFun (U l) (V l))
    (hU2 : ∀ l j p, MemLp (fun ω => U l ω j p) 2) (hUrow : ∀ l j, iIndepFun (fun p ω => U l ω j p))
    (hUmean : ∀ l j p, ∫ ω, U l ω j p = 0) (hUvar : ∀ l j p, ∫ ω, (U l ω j p) ^ 2 = s1 ^ 2)
    (hV2 : ∀ l i j, MemLp (fun ω => V l ω i j) 2) (hVrow : ∀ l i, iIndepFun (fun j ω => V l ω i j))
    (hVmean : ∀ l i j, ∫ ω, V l ω i j = 0) (hVvar : ∀ l i j, ∫ ω, (V l ω i j) ^ 2 = s2 ^ 2)
    (hx0 : ∀ ω, x 0 ω = x0)
    (hrec : ∀ l ω i, x (l + 1) ω i = Ops.residualAdd (x l ω i) (mlpBranch k1 k2 eps γ act (U l ω) (V l ω) (x l ω) i) a) :
    (∀ l i, MemLp (fun ω => x l ω i) 2) ∧
    (∀ l, IndepFun (fun ω => (U l ω, V l ω)) (x l)) ∧
    (∀ l, IndepFun (fun ω => (x l ω, U l ω)) (V l)) ∧
    (∀ l, ∫ ω, ∑ i, x l ω i * mlpBranch k1 k2 eps γ act (U l ω) (V l ω) (x l ω) i = 0) ∧
    (∀ l j, ∫ ω, (Ops.linear k1 (U l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) j) ^ 2
      = k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * ∫ ω, Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => γ) (x l ω))))) ∧
    (∀ l, ∫ ω, Ops.meanSquare n (x (l + 1) ω)
      = (∫ ω, Ops.meanSquare n (x l ω))
        + a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ∑ j, ∫ ω, act (Ops.linear k1 (U l ω) (Ops.rmsnormGain eps (fun _ => γ) (x l ω)) j) ^ 2))) ∧
    (∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
      ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2))))))))) ∧
    (∀ (c : ℝ), (∀ z, act z ^ 2 + act (-z) ^ 2 = c * z ^ 2) →
      (∀ l j p, Measure.map (fun ω => -U l ω j p) volume = Measure.map (fun ω => U l ω j p) volume) →
      eps = 0 → (∀ l, ∀ᵐ ω, x l ω ≠ 0) → ∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
        = Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (c / 2 * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2))))))))) := by
  set G : (Fin n → ℝ) → Fin n → ℝ := fun v => Ops.rmsnormGain eps (fun _ => γ) v with hGdef
  have hGm : Measurable G := measurable_rmsnormGain n eps γ
  have hGj : ∀ j, Measurable (fun v => G v j) := fun j => (measurable_pi_apply j).comp hGm
  set Cn : ℝ := Real.sqrt (n * γ ^ 2) with hCdef
  have hCn : 0 ≤ Cn := Real.sqrt_nonneg _
  have hGb : ∀ v j, |G v j| ≤ Cn := fun v j => Real.abs_le_sqrt (rmsnormGain_sq_le n eps γ heps v j)
  -- the filtration argument with the pair (U_l, V_l) as the l-th weight
  set P : ℕ → Ω → (Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ) := fun l ω => (U l ω, V l ω) with hPdef
  have hPm : ∀ l, Measurable (P l) := fun l => (hUm l).prodMk (hVm l)
  set F : (Fin n → ℝ) × ((Fin m → Fin n → ℝ) × (Fin n → Fin m → ℝ)) → Fin n → ℝ :=
    fun q i => Ops.residualAdd (q.1 i) (mlpBranch k1 k2 eps γ act q.2.1 q.2.2 q.1 i) a with hFdef
  have hFm : Measurable F := measurable_mlpBranch_block n m a k1 k2 eps γ act hact
  have hrec' : ∀ l ω, x (l + 1) ω = F (x l ω, P l ω) := fun l ω => funext fun i => by rw [hrec l ω i]
  have hpast := measurable_past P x F hFm x0 hx0 hrec'
  have hPx : ∀ l, IndepFun (P l) (x l) := fun l => indepFun_of_past P hPm hind (x l) l (hpast l)
  have hxm : ∀ l, Measurable (x l) := fun l => (hpast l).mono (iSup₂_le fun j _ => (hPm j).comap_le) le_rfl
  have hUx : ∀ l, IndepFun (U l) (x l) := fun l => (hPx l).comp measurable_fst measurable_id
  have hVxU : ∀ l, IndepFun (fun ω => (x l ω, U l ω)) (V l) := fun l =>
    indepFun_pair_of_indep (x l) (U l) (V l) (hxm l) (hUm l) (hVm l) (hPx l).symm (hUV l)
  -- the pieces of block l
  have hGx : ∀ l j, Measurable (fun ω => G (x l ω) j) := fun l j => (hGj j).comp (hxm l)
  have hGL2 : ∀ l j, MemLp (fun ω => G (x l ω) j) 2 := fun l j =>
    (memLp_const Cn).of_le (hGx l j).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      simp only [Real.norm_eq_abs, abs_of_nonneg hCn]
      exact hGb _ _)
  -- hidden pre-activation h_j = (Σ_p U_jp G_p) k1
  have hUG : ∀ l j, IndepFun (fun ω p => U l ω j p) (fun ω p => G (x l ω) p) := fun l j =>
    (hUx l).comp (φ := fun M : Fin m → Fin n → ℝ => M j) (ψ := G) (measurable_pi_apply j) hGm
  have hUunc : ∀ l j, ∀ p p', p ≠ p' → ∫ ω, U l ω j p * U l ω j p' = 0 := fun l j =>
    uncorrelated_of_iIndep (fun p ω => U l ω j p) (hU2 l j) (hUrow l j) (hUmean l j)
  have hh2 : ∀ l j, MemLp (fun ω => (∑ p, U l ω j p * G (x l ω) p) * k1) 2 := fun l j =>
    layer_memLp k1 (fun p ω => U l ω j p) (fun p ω => G (x l ω) p) (hU2 l j) (hGL2 l) (hUG l j)
  have hhm : ∀ l j, ∫ ω, ((∑ p, U l ω j p * G (x l ω) p) * k1) ^ 2
      = k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * ∫ ω, Ops.meanSquare n (G (x l ω)))) := by
    intro l j
    have hsumG : ∑ p, ∫ ω, G (x l ω) p ^ 2 = (n : ℝ) * ∫ ω, Ops.meanSquare n (G (x l ω)) := by
      simp only [Ops.meanSquare_eq]
      rw [integral_div, integral_finsetSum _ fun p _ => (hGL2 l p).integrable_sq]
      rcases Nat.eq_zero_or_pos n with hn | hn
      · subst hn; simp
      · have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
        field_simp
    rw [layer_second_moment k1 s1 (fun p ω => U l ω j p) (fun p ω => G (x l ω) p) (hU2 l j) (hGL2 l) (hUG l j)
      (hUunc l j) (hUvar l j), hsumG]
  -- φ_j = act h_j
  set φ : ℕ → Fin m → Ω → ℝ := fun l j ω => act ((∑ p, U l ω j p * G (x l ω) p) * k1) with hφdef
  have hφ2 : ∀ l j, MemLp (φ l j) 2 := fun l j => act_memLp_of_sq_le act hact C hC _ (hh2 l j)
  have hΦm : Measurable (fun q : (Fin n → ℝ) × (Fin m → Fin n → ℝ) =>
      fun j => act ((∑ p, q.2 j p * G q.1 p) * k1)) := by
    refine Measurable.of_eval fun j => hact.comp ((Finset.measurable_sum _ fun p _ => ?_).mul_const k1)
    have h1 : Measurable (fun q : (Fin n → ℝ) × (Fin m → Fin n → ℝ) => q.2 j p) := by fun_prop
    have h2 : Measurable (fun q : (Fin n → ℝ) × (Fin m → Fin n → ℝ) => G q.1 p) := (hGj p).comp measurable_fst
    exact h1.mul h2
  have hVφ : ∀ l i, IndepFun (fun ω j => V l ω i j) (fun ω j => φ l j ω) := fun l i =>
    ((hVxU l).symm.comp (φ := fun M : Fin n → Fin m → ℝ => M i) (measurable_pi_apply i) hΦm)
  have hVunc : ∀ l i, ∀ j j', j ≠ j' → ∫ ω, V l ω i j * V l ω i j' = 0 := fun l i =>
    uncorrelated_of_iIndep (fun j ω => V l ω i j) (hV2 l i) (hVrow l i) (hVmean l i)
  -- the branch f_i = (Σ_j V_ij φ_j) k2
  have hf : ∀ l i, MemLp (fun ω => (∑ j, V l ω i j * φ l j ω) * k2) 2 := fun l i =>
    layer_memLp k2 (fun j ω => V l ω i j) (φ l) (hV2 l i) (hφ2 l) (hVφ l i)
  have hf2 : ∀ l i, ∫ ω, ((∑ j, V l ω i j * φ l j ω) * k2) ^ 2 = k2 ^ 2 * (s2 ^ 2 * ∑ j, ∫ ω, φ l j ω ^ 2) :=
    fun l i => layer_second_moment k2 s2 (fun j ω => V l ω i j) (φ l) (hV2 l i) (hφ2 l) (hVφ l i) (hVunc l i)
      (hVvar l i)
  have hstep : ∀ l ω i, x (l + 1) ω i = x l ω i + a * ((∑ j, V l ω i j * φ l j ω) * k2) := by
    intro l ω i
    rw [hrec l ω i]
    simp [Ops.residualAdd, mlpBranch, linear_apply, hφdef, hGdef]
  have hx2 : ∀ l i, MemLp (fun ω => x l ω i) 2 := by
    intro l
    induction l with
    | zero => intro i; simp_rw [hx0]; exact memLp_const _
    | succ l ih =>
      intro i
      simp_rw [hstep l]
      exact (ih i).add ((hf l i).const_mul a)
  -- the branch is uncorrelated with the stream: E[V_ij (φ_j x_i)] = 0 (V ⟂ (x, U))
  have hcorr : ∀ l i, ∫ ω, x l ω i * ((∑ j, V l ω i j * φ l j ω) * k2) = 0 := by
    intro l i
    have hI : ∀ j, IndepFun (fun ω => V l ω i j) (fun ω => φ l j ω * x l ω i) := by
      intro j
      have hψ : Measurable (fun q : (Fin n → ℝ) × (Fin m → Fin n → ℝ) =>
          act ((∑ p, q.2 j p * G q.1 p) * k1) * q.1 i) :=
        ((measurable_pi_apply j).comp hΦm).mul ((measurable_pi_apply i).comp measurable_fst)
      exact (hVxU l).symm.comp (φ := fun M : Fin n → Fin m → ℝ => M i j)
        ((measurable_pi_apply j).comp (measurable_pi_apply i)) hψ
    have hφx : ∀ j, Integrable (fun ω => φ l j ω * x l ω i) := fun j => (hφ2 l j).integrable_mul (hx2 l i)
    have hint : ∀ j, Integrable (fun ω => V l ω i j * (φ l j ω * x l ω i)) := fun j =>
      (hI j).integrable_mul ((hV2 l i j).integrable one_le_two) (hφx j)
    calc ∫ ω, x l ω i * ((∑ j, V l ω i j * φ l j ω) * k2)
        = ∫ ω, ∑ j, k2 * (V l ω i j * (φ l j ω * x l ω i)) := by
          congr 1; ext ω
          rw [Finset.sum_mul, Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => by ring
      _ = 0 := by
          rw [integral_finsetSum _ fun j _ => (hint j).const_mul k2]
          refine Finset.sum_eq_zero fun j _ => ?_
          rw [integral_const_mul, (hI j).integral_fun_mul_eq_mul_integral
            (hV2 l i j).aestronglyMeasurable (hφx j).aestronglyMeasurable, hVmean l i j, zero_mul, mul_zero]
  -- the one-step identity for the mean square
  have hms : ∀ l, ∫ ω, Ops.meanSquare n (x (l + 1) ω)
      = (∫ ω, Ops.meanSquare n (x l ω)) + a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ∑ j, ∫ ω, φ l j ω ^ 2)) := by
    intro l
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_div,
      integral_finsetSum _ fun i _ => (hx2 (l + 1) i).integrable_sq,
      integral_finsetSum _ fun i _ => (hx2 l i).integrable_sq]
    have hi : ∀ i, ∫ ω, x (l + 1) ω i ^ 2
        = (∫ ω, x l ω i ^ 2) + a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ∑ j, ∫ ω, φ l j ω ^ 2)) := by
      intro i
      simp_rw [hstep l]
      have h1 : Integrable (fun ω => x l ω i ^ 2) := (hx2 l i).integrable_sq
      have h2 : Integrable (fun ω => (2 * a) * (x l ω i * ((∑ j, V l ω i j * φ l j ω) * k2))) :=
        ((hx2 l i).integrable_mul (hf l i)).const_mul _
      have h3 : Integrable (fun ω => a ^ 2 * ((∑ j, V l ω i j * φ l j ω) * k2) ^ 2) :=
        (hf l i).integrable_sq.const_mul _
      have h12 : Integrable (fun ω => x l ω i ^ 2 + (2 * a) * (x l ω i * ((∑ j, V l ω i j * φ l j ω) * k2))) :=
        h1.add h2
      calc ∫ ω, (x l ω i + a * ((∑ j, V l ω i j * φ l j ω) * k2)) ^ 2
          = ∫ ω, (x l ω i ^ 2 + (2 * a) * (x l ω i * ((∑ j, V l ω i j * φ l j ω) * k2)))
              + a ^ 2 * ((∑ j, V l ω i j * φ l j ω) * k2) ^ 2 := by
            congr 1; ext ω; ring
        _ = _ := by
            rw [integral_add h12 h3, integral_add h1 h2, integral_const_mul, integral_const_mul,
              hcorr l i, hf2 l i]
            ring
    simp only [hi]
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rcases Nat.eq_zero_or_pos n with hn | hn
    · -- no stream coordinates: the hidden pre-activations are 0 and act 0 = 0 (from act² ≤ C z²)
      have hact0 : act 0 = 0 := by
        have := hC 0
        simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero] at this
        exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp (le_antisymm this (sq_nonneg _))
      subst hn; simp [hφdef, hact0]
    · have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
      field_simp
  have hC0 : 0 ≤ C := by
    have := hC 1
    nlinarith [sq_nonneg (act 1)]
  -- E ms(norm x_l) ≤ γ²
  have hGle : ∀ l, ∫ ω, Ops.meanSquare n (G (x l ω)) ≤ γ ^ 2 := fun l => by
    calc ∫ ω, Ops.meanSquare n (G (x l ω)) ≤ ∫ _ω : Ω, γ ^ 2 :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun ω => Ops.meanSquare_nonneg _ _)
            (integrable_const _) (Filter.Eventually.of_forall fun ω => meanSquare_rmsnormGain_le n eps γ heps (x l ω))
      _ = γ ^ 2 := by simp
  have hbound : ∀ L : ℕ, ∫ ω, Ops.meanSquare n (x L ω)
      ≤ Ops.meanSquare n x0 + (L : ℝ) * (a ^ 2 * (k2 ^ 2 * (s2 ^ 2 * ((m : ℝ) * (C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2)))))))) := by
    intro L
    induction L with
    | zero => simp [hx0]
    | succ L ih =>
      rw [hms L]
      have hφb : ∀ j, ∫ ω, φ L j ω ^ 2 ≤ C * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2))) := by
        intro j
        refine (act_sq_le_of_sq_le act hact C hC _ (hh2 L j)).trans (mul_le_mul_of_nonneg_left ?_ hC0)
        rw [hhm L j]
        have : 0 ≤ k1 ^ 2 * (s1 ^ 2 * (n : ℝ)) := by positivity
        have := mul_le_mul_of_nonneg_left (hGle L) this
        nlinarith
      have hsum := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hφb j
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
      have hc : 0 ≤ a ^ 2 * (k2 ^ 2 * s2 ^ 2) := by positivity
      have := mul_le_mul_of_nonneg_left hsum hc
      push_cast
      nlinarith
  refine ⟨hx2, hPx, hVxU, fun l => ?_, fun l j => ?_, fun l => ?_, hbound, ?_⟩
  · have hint : ∀ i, Integrable (fun ω => x l ω i * ((∑ j, V l ω i j * φ l j ω) * k2)) :=
      fun i => (hx2 l i).integrable_mul (hf l i)
    have h0 : ∫ ω, ∑ i, x l ω i * ((∑ j, V l ω i j * φ l j ω) * k2) = 0 := by
      rw [integral_finsetSum _ fun i _ => hint i]
      exact Finset.sum_eq_zero fun i _ => hcorr l i
    simpa [mlpBranch, linear_apply, hφdef, hGdef] using h0
  · simpa [linear_apply, hGdef] using hhm l j
  · simpa [linear_apply, hφdef, hGdef] using hms l
  · intro c hflip hsym heps0 hnz L
    have hG : ∀ l, ∫ ω, Ops.meanSquare n (G (x l ω)) = γ ^ 2 := by
      intro l
      rw [integral_congr_ae ((hnz l).mono fun ω hω => (show Ops.meanSquare n (G (x l ω)) = γ ^ 2 by
        simp only [hGdef]; rw [heps0]; exact meanSquare_rmsnormGain_of_ne_zero n γ (x l ω) hω))]
      simp
    have hφe : ∀ l j, ∫ ω, φ l j ω ^ 2 = c / 2 * (k1 ^ 2 * (s1 ^ 2 * ((n : ℝ) * γ ^ 2))) := by
      intro l j
      have hrowsym := row_symmetric (fun p ω => U l ω j p)
        (fun p => (measurable_pi_apply p).comp ((measurable_pi_apply j).comp (hUm l))) (hUrow l j) (hsym l j)
      have hRZ : IndepFun (fun ω p => U l ω j p) (x l) :=
        (hUx l).comp (φ := fun M : Fin m → Fin n → ℝ => M j) (ψ := id) (measurable_pi_apply j) measurable_id
      have := act_sq_of_flip_layer act hact c hflip k1 (fun p ω => U l ω j p) (x l) G
        (fun p => (measurable_pi_apply p).comp ((measurable_pi_apply j).comp (hUm l))) (hxm l) hGm hrowsym hRZ
        (hh2 l j)
      simp only [hφdef]
      rw [this, hhm l j, hG l]
    induction L with
    | zero => simp [hx0]
    | succ L ih =>
      rw [hms L, ih]
      simp only [hφe L]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      push_cast
      ring

end Comp3
end TensorEngine
