/- The part of `Proofs/TrainedRules/Split.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.RuleCheck.ForwardBasic
import TensorEngine.Proofs.TrainedRules.Theta

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- ms(a + b) <= 2 (ms a + ms b). -/
theorem ms_add_le (n : ℕ) (a b : Fin n → ℝ) :
    Ops.meanSquare n (fun i => a i + b i) ≤ 2 * (Ops.meanSquare n a + Ops.meanSquare n b) := by
  simp only [Ops.meanSquare_eq]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  rw [← add_div, mul_div_assoc']
  apply div_le_div_of_nonneg_right _ hn
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  nlinarith [sq_nonneg (a i - b i)]

/-- The executed linear map is additive in its input. -/
theorem linear_add_apply (k : ℝ) {m n : ℕ} (W : Fin m → Fin n → ℝ) (a b : Fin n → ℝ) :
    Ops.linear k W (fun j => a j + b j) = fun i => Ops.linear k W a i + Ops.linear k W b i := by
  funext i
  simp only [Ops.linear_apply, mul_add, Finset.sum_add_distrib, add_mul]

/-- The scale of the split gain: with a built part of relative size qs (scale s <= 0) and a constant Ke for the rest, the
    gain 128 qs (n + n^2/m) + 2 Ke n has the scale of any pg >= fan_in/2 and >= fan_in - fan_out/2 + s (the model's
    `propagationGain`, `propagationGain_ge`). -/
theorem upper_split_gain {nn m : ℝ → ℕ} {fi fo s pg : Exp} {qs : ℝ → ℝ} (hr : ∀ a, 0 ≤ r a)
    (hn : ThetaSize A r nn fi) (hmN : ThetaSize A r m fo) (hs : Upper A r qs s) (hqs : Nonneg qs)
    (hs0 : ∀ x, get s x ≤ 0) (Ke : ℝ) (hKe : 0 ≤ Ke)
    (h1 : ∀ x, get (fi.smul (1 / 2)) x ≤ get pg x)
    (h2 : ∀ x, get ((fi.sub (fo.smul (1 / 2))).add s) x ≤ get pg x) :
    Upper A r (fun N => 128 * qs N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * Ke * (nn N : ℝ)) pg := by
  obtain ⟨cn, hcn, hnu⟩ := hn.upper
  obtain ⟨cm, hcm, hml⟩ := hmN.lower
  obtain ⟨Cs, hCs0, hCs⟩ := upper_nonneg_const hs
  have v1 := val_mono A r hr h1
  have v2 := val_mono A r hr h2
  have v3 := val_mono A r hr (g := Exp.one) (fun x => (hs0 x).trans (le_of_eq (get_one x).symm))
  simp only [val_smul, val_sub, val_add, val_one] at v1 v2 v3
  push_cast at v1 v2
  refine ⟨128 * Cs * cn + 128 * Cs * (cn ^ 2 / cm) + 2 * Ke * cn, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  set a := val A r fi
  set b := val A r fo
  set p := val A r pg
  set vs := val A r s
  have hb : (0 : ℝ) < N ^ b := Real.rpow_pos_of_pos hN0 _
  have hnn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  have hmpos : 0 < cm * N ^ b := mul_pos hcm hb
  have hq0 := hqs N hN
  have hqle : qs N ≤ Cs * N ^ (2 * vs) := hCs N hN
  have hnle : (nn N : ℝ) ≤ cn * N ^ a := hnu N hN
  have hsq : (nn N : ℝ) ^ 2 / m N ≤ cn ^ 2 / cm * N ^ (a + a - b) := by
    have h1' : (nn N : ℝ) ^ 2 ≤ (cn * N ^ a) ^ 2 := pow_le_pow_left₀ hnn0 hnle 2
    calc (nn N : ℝ) ^ 2 / m N ≤ (cn * N ^ a) ^ 2 / (cm * N ^ b) :=
          div_le_div₀ (by positivity) h1' hmpos (hml N hN)
      _ = cn ^ 2 / cm * N ^ (a + a - b) := by
          rw [Real.rpow_sub hN0, Real.rpow_add hN0]
          field_simp
  have e1 : N ^ (2 * vs) * N ^ a ≤ N ^ (2 * p) := by
    rw [← Real.rpow_add hN0]
    exact Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have e2 : N ^ (2 * vs) * N ^ (a + a - b) ≤ N ^ (2 * p) := by
    rw [← Real.rpow_add hN0]
    exact Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have e3 : N ^ a ≤ N ^ (2 * p) := Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have hqn : qs N * (nn N : ℝ) ≤ Cs * cn * (N ^ (2 * vs) * N ^ a) := by
    calc qs N * (nn N : ℝ) ≤ (Cs * N ^ (2 * vs)) * (cn * N ^ a) :=
          mul_le_mul hqle hnle hnn0 (mul_nonneg hCs0 (by positivity))
      _ = Cs * cn * (N ^ (2 * vs) * N ^ a) := by ring
  have hqs2 : qs N * ((nn N : ℝ) ^ 2 / m N) ≤ Cs * (cn ^ 2 / cm) * (N ^ (2 * vs) * N ^ (a + a - b)) := by
    calc qs N * ((nn N : ℝ) ^ 2 / m N) ≤ (Cs * N ^ (2 * vs)) * (cn ^ 2 / cm * N ^ (a + a - b)) :=
          mul_le_mul hqle hsq (by positivity) (mul_nonneg hCs0 (by positivity))
      _ = Cs * (cn ^ 2 / cm) * (N ^ (2 * vs) * N ^ (a + a - b)) := by ring
  show 128 * qs N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * Ke * (nn N : ℝ) ≤ _
  have hP2 : 0 ≤ N ^ (2 * p) := by positivity
  calc 128 * qs N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * Ke * (nn N : ℝ)
      = 128 * (qs N * (nn N : ℝ)) + 128 * (qs N * ((nn N : ℝ) ^ 2 / m N)) + 2 * Ke * (nn N : ℝ) := by ring
    _ ≤ 128 * (Cs * cn * (N ^ (2 * vs) * N ^ a)) + 128 * (Cs * (cn ^ 2 / cm) * (N ^ (2 * vs) * N ^ (a + a - b)))
        + 2 * Ke * (cn * N ^ a) := by
        have := mul_le_mul_of_nonneg_left hnle (by positivity : 0 ≤ 2 * Ke)
        linarith
    _ ≤ 128 * (Cs * cn * N ^ (2 * p)) + 128 * (Cs * (cn ^ 2 / cm) * N ^ (2 * p)) + 2 * Ke * (cn * N ^ (2 * p)) := by
        have a1 := mul_le_mul_of_nonneg_left e1 (by positivity : 0 ≤ Cs * cn)
        have a2 := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ Cs * (cn ^ 2 / cm))
        have a3 := mul_le_mul_of_nonneg_left e3 (by positivity : 0 ≤ 2 * Ke * cn)
        nlinarith
    _ = _ := by ring

/-! ### The finite-width identity of claims.PROPAGATION_SPLIT (one Gaussian matrix) -/

/-- The operator-norm event of one matrix Z (p x m): |Z u|^2 <= 64 (m + p) |u|^2 for every u. -/
def OpEv {Ω : Type} {m p : ℕ} (Z : Fin p → Fin m → Ω → ℝ) : Set Ω :=
  {ω | ∀ u : Fin m → ℝ, ∑ i, (∑ j, Z i j ω * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}

theorem measurableSet_opEv {Ω : Type} [MeasurableSpace Ω] {m p : ℕ} (Z : Fin p → Fin m → Ω → ℝ)
    (hZ : ∀ i j, Measurable (Z i j)) : MeasurableSet (OpEv Z) := by
  let C : Set (Fin p → Fin m → ℝ) :=
    {M | ∀ u : Fin m → ℝ, ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}
  have hC : IsClosed C := by
    have : C = ⋂ u : Fin m → ℝ, {M | ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2} := by
      ext M; simp [C]
    rw [this]
    refine isClosed_iInter fun u => isClosed_le ?_ continuous_const
    fun_prop
  have hmeas : Measurable fun ω : Ω => fun i j => Z i j ω :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => hZ i j
  exact hC.measurableSet.preimage hmeas

end TensorEngine.Rules.Trained
