import Batteries.Tactic.OpenPrivate
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.LinearCombination
import TensorEngine.OpsReal
import TensorEngine.Proofs.AdamSdeLimit.Rates
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.OddGauss
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsAS.Stable
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.GaussLayer2
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesProd
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.Basic.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.MeasureTheory.MeasurableSpace.Instances
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.InnerProductSpace.GramMatrix
import Mathlib.Algebra.Order.Interval.Finset.SuccPred
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Frozen

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

open private MuSample RowField RowExpr RowExpr.congr RowExpr.sum RowExpr.mul RowExpr.input
  RowExpr.scalar RowExpr.mat RowExpr.map RowExpr.activation RowExpr.swap RowExpr.column
  RowExpr.mean RowExpr.sub RowExpr.probe MuSample.mk MuSample.n MuSample.pos MuSample.c MuSample.z
  matrixEdge compile_row_exprs MuEdge MuEdge.layer MuEdge.atRow MuEdge.input MuEdge.middle
  MuEdge.output
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open private FieldIndex fieldSlot fieldCov fieldGaussian fieldGaussian_pair bp_field_law
  pass_marginals from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private MuState MuState.input MuState.action MuPast mu_initial_state mu_history_state
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open private normal_of_rows from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private edgeAverage tangent_isFiniteMeasure from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private updatePrefix layerLogit layerLogit_deriv segmentWeights baseSamples edgeAverage
  edgeAverage_mono from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private layerSum_eq_on from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- One neuron index suffices at the boundary, while a square weight reads two neurons. -/
private def edgeRowMax {n : ℕ} (D : Rows n) : Edge H d n → ℝ
  | .input i _ => D i
  | .middle _ i j => max (D i) (D j)
  | .output i => D i

/-- Replicating a row on a square layer costs at most twice its empirical second moment. -/
private theorem edgeRowMax_energy {n : ℕ} (hn : 0 < n) (l : Layer H) (D : Rows n)
    {v : ℝ} (hv : 0 ≤ v) (hD : ∑ i, D i ^ 2 ≤ (n : ℝ) * v) :
    edgeAverage l (fun e : Edge H d n => edgeRowMax D e ^ 2) ≤ (d + 2 : ℝ) * v := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  change layerSum _ l / _ ≤ _
  by_cases h₀ : l.val = 0
  · have he : 2 * NT.countExponent l = 1 := by norm_num [NT.countExponent, h₀]
    rw [he, Real.rpow_one, div_le_iff₀ hn']
    simp only [layerSum, dif_pos h₀, edgeRowMax, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum]
    nlinarith only [mul_le_mul_of_nonneg_left hD (Nat.cast_nonneg d), mul_nonneg hn'.le hv]
  by_cases hm : l.val ≤ H
  · have ho : l ≠ Fin.last (H+1) := by
      intro h
      subst l
      change H+1 ≤ H at hm
      omega
    have he : 2 * NT.countExponent l = 2 := by norm_num [NT.countExponent, h₀, ho]
    rw [he, Real.rpow_two, div_le_iff₀ (sq_pos_of_pos hn')]
    simp only [layerSum, dif_neg h₀, dif_pos hm, edgeRowMax]
    have hmax (i j : Fin n) : (max (D i) (D j))^2 ≤ D i^2 + D j^2 := by
      rcases le_total (D i) (D j) with h | h
      · rw [max_eq_right h]
        exact le_add_of_nonneg_left (sq_nonneg _)
      · rw [max_eq_left h]
        exact le_add_of_nonneg_right (sq_nonneg _)
    calc
      _ ≤ ∑ i, ∑ j, (D i^2 + D j^2) :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hmax i j
      _ = 2 * (n : ℝ) * ∑ i, D i^2 := by
        simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, ← Finset.mul_sum]
        ring
      _ ≤ 2 * (n : ℝ) * ((n : ℝ) * v) := mul_le_mul_of_nonneg_left hD (by positivity)
      _ ≤ _ := by nlinarith only [mul_nonneg (Nat.cast_nonneg d) (mul_nonneg hv (sq_nonneg (n : ℝ)))]
  · have ho : l = Fin.last (H+1) := by
      apply Fin.ext
      have hl := l.isLt
      change l.val = H+1
      omega
    have he : 2 * NT.countExponent l = 1 := by norm_num [NT.countExponent, ho]
    rw [he, Real.rpow_one, div_le_iff₀ hn']
    simp only [layerSum, dif_neg h₀, dif_neg hm, edgeRowMax]
    have hnv := mul_nonneg hv hn'.le
    exact hD.trans (by nlinarith only [mul_nonneg (Nat.cast_nonneg d) hnv, hnv])

/-- The reverse factor carries the optimizer's width units on each physical edge. -/
private def jacobianFactor {n : ℕ} (W : Weights H d n) (b : Fin B) (back : Bool)
    (e : Edge H d n) : ℝ :=
  if back then (n : ℝ) ^ (p.d e.layer - p.a e.layer) * (match e with
    | .input i _ => sensitivity E.φ E.data W 0 b i
    | .middle k i _ => sensitivity E.φ E.data W (k.val+1) b i
    | .output _ => 1)
  else match e with
    | .input _ j => E.data b j
    | .middle k _ j => E.φ (preact E.φ E.data W k.val b j)
    | .output j => E.φ (preact E.φ E.data W H b j)

/-- Multiplying the two row factors recovers the executed Jacobian in optimizer units. -/
private theorem jacobianFactor_mul {n : ℕ} (W : Weights H d n) (b : Fin B) (e : Edge H d n) :
    E.jacobianFactor p W b true e * E.jacobianFactor p W b false e =
      (n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data W b e := by
  cases e <;> simp [jacobianFactor, jacobian, mul_assoc]

/-- The mixed pass occupies the head slot and each history slot reads its executed weights. -/
private def prescribedPasses (T : Schedule B) (s : ℕ) (l : Layer H) {n : ℕ}
    (z : Draw H d n) (t : ℝ) : Fin ((s+1)+1) → Weights H d n :=
  Fin.cons (segmentWeights (E.weights p T s z) (E.weights p T (s+1) z) l t)
    (history p E.φ E.data (E.routine T) 0 (plain H d) z s)

open private primitive_rows_succ RowLine RowLine.ofProgram RowLine.next RowLine.regValue
  vectorValue snocRow from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- Even on a Gaussian tail event, a finite primitive prefix grows at most polynomially. -/
private theorem primitive_coarse_rows {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 2 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ (z : Draw H d n) (c : Rows J) (x : ℝ),
      C ≤ x → (n : ℝ) ≤ x → ‖z‖ ≤ x → ‖c‖ ≤ x → ∀ i, ‖P.rows K c z i‖ ≤ x^q := by
  induction K with
  | zero =>
    refine ⟨2,0,le_rfl,?_⟩
    intro n hn z c x hx _ _ _ i
    exact (pi_norm_le_iff_of_nonneg (by simp : 0 ≤ x^0)).2 fun j => j.elim0
  | succ k ih =>
    obtain ⟨C,q,hC,ih⟩ := ih
    obtain ⟨L,b,hL⟩ := P.regular k
    let σ := match P.step k with
      | .matMul _ _ a => |a|
      | _ => 0
    let a := (q+2)*(b+1)+1
    refine ⟨max C (max (|P.kernel 0 k 0 0|+|L|) σ), a+3, hC.trans (le_max_left _ _), ?_⟩
    intro n hn z c x hcx hnx hzx hsc i
    have hxC := (le_max_left _ _).trans hcx
    have hx₂ := hC.trans hxC
    have hx : 1 ≤ x := by linarith
    have hx₀ := zero_le_one.trans hx
    have hs := (le_max_right _ _).trans hcx
    have hσ := (le_max_right _ _).trans hs
    have hbias := (le_max_left _ _).trans hs
    let w := MuSample.mk n hn c z
    let X := P.rows k c z
    let h := RowLine.regValue (RowLine.ofProgram P k) w X
    have hX (j : Fin n) : ‖X j‖ ≤ x^(q+1) :=
      (ih n hn z c x hxC hnx hzx hsc j).trans (pow_le_pow_right₀ hx (Nat.le_succ q))
    have hxq : x ≤ x^(q+1) := by
      simpa only [pow_one] using pow_le_pow_right₀ hx (show 1 ≤ q+1 by omega)
    have hker (v : Slots k (P.order k)) (hv : ‖v‖ ≤ x^(q+1)) :
        |P.kernel c k v.1 v.2| ≤ x^a := by
      have hpair : ‖(c,v)‖ ≤ x^(q+1) := max_le (hsc.trans hxq) hv
      have hpow : 1+‖(c,v)‖ ≤ x^(q+2) := by
        rw [pow_succ x (q+1)]
        nlinarith only [hpair, one_le_pow₀ hx (n := q+1),
          mul_nonneg (pow_nonneg hx₀ (q+1)) (sub_nonneg.mpr hx₂)]
      calc
        _ ≤ (|P.kernel 0 k 0 0|+|L|)*(1+‖(c,v)‖)^(b+1) := hL.growth _
        _ ≤ x*(x^(q+2))^(b+1) := mul_le_mul hbias
          (pow_le_pow_left₀ (by positivity) hpow _) (by positivity) hx₀
        _ = x^a := by rw [← pow_mul, mul_comm, ← pow_succ]
    have hh (j : Fin n) : |h j| ≤ x^a := by
      let f := fun β : Fin (P.order k) → Fin n => match P.step k with
        | .input _ => (1 : ℝ)
        | _ => P.kernel c k (X j) (fun t => X (β t))
      have hpt (β) : |f β| ≤ x^a := by
        have he := hker (X j, fun t => X (β t)) (max_le (hX j)
          ((pi_norm_le_iff_of_nonneg (pow_nonneg hx₀ _)).2 fun t => hX (β t)))
        cases hstep : P.step k <;> simp only [f, hstep, abs_one] <;>
          first | exact he | exact one_le_pow₀ hx
      change |(∑ β, f β)/(n : ℝ)^(P.order k)| ≤ x^a
      rw [abs_div, abs_pow, Nat.abs_cast, div_le_iff₀ (pow_pos (Nat.cast_pos.mpr hn) _)]
      exact (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun β _ => hpt β).trans_eq (by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul,
          Nat.cast_pow, mul_comm]))
    have hG (j : Fin n) : |vectorValue (P.step k) w h j| ≤ x^(a+3) := by
      have hsum (v : Rows n) (hv : ∀ u, |v u| ≤ x^(a+2)) :
          |(∑ u, v u) * (1/√(n : ℝ))| ≤ x^(a+3) := by
        have hroot : 1 ≤ √(n : ℝ) := Real.one_le_sqrt.mpr (by exact_mod_cast hn)
        have hcoef : |1/√(n : ℝ)| ≤ 1 := by
          rw [abs_of_nonneg (by positivity)]
          simpa only [div_one] using one_div_le_one_div_of_le zero_lt_one hroot
        have ht : |∑ u, v u| ≤ ∑ _ : Fin n, x^(a+2) :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun u _ => hv u)
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at ht
        rw [abs_mul, pow_succ x (a+2)]
        exact (mul_le_mul_of_nonneg_left hcoef (abs_nonneg _)).trans (by
          rw [mul_one, mul_comm (x^(a+2))]
          exact ht.trans (mul_le_mul_of_nonneg_right hnx (pow_nonneg hx₀ _)))
      have noise (v : Programs.Idx H n) : |z.2 v| ≤ x :=
        (norm_le_pi_norm z.2 v).trans ((norm_snd_le z).trans hzx)
      cases hstep : P.step k with
      | register => simpa [vectorValue] using pow_nonneg hx₀ (a+3)
      | input v =>
        have hrow := (norm_le_pi_norm (z.1 j) v).trans ((norm_le_pi_norm z.1 j).trans ((norm_fst_le z).trans hzx))
        exact hrow.trans (by simpa only [pow_one] using pow_le_pow_right₀ hx (show 1 ≤ a+3 by omega))
      | matMul m tr v =>
        have hv : |v| ≤ x := by simpa only [σ,hstep] using hσ
        have hprod (i' j' u : Fin n) : |z.2 (m,i',j') * (v*h u)| ≤ x^(a+2) := by
          simp only [abs_mul]
          calc
            _ ≤ x*(x*x^a) := mul_le_mul (noise _) (mul_le_mul hv (hh u) (abs_nonneg _) hx₀)
              (mul_nonneg (abs_nonneg _) (abs_nonneg _)) hx₀
            _ = _ := by rw [pow_succ x (a+1), pow_succ]; ring
        cases tr with
        | false =>
          simp only [vectorValue, Bool.false_eq_true, if_false, Ops.linear_apply]
          exact hsum _ fun u => hprod j u u
        | true =>
          simp only [vectorValue, if_true, Ops.linearT_apply]
          apply hsum
          intro u
          change |(v*h u) * z.2 (m,u,j)| ≤ _
          rw [mul_comm (v*h u)]
          exact hprod u j u
    change ‖P.rows (k+1) (MuSample.c w) (MuSample.z w) i‖ ≤ _
    rw [primitive_rows_succ P k w]
    apply (pi_norm_le_iff_of_nonneg (pow_nonneg hx₀ _)).2
    have hold (j : Fin (k+k)) : |X i j| ≤ x^(a+3) :=
      (norm_le_pi_norm (X i) j).trans ((hX i).trans (pow_le_pow_right₀ hx (by
        dsimp only [a]
        nlinarith only [Nat.zero_le ((q+2)*b)])))
    intro j
    refine Fin.addCases (fun v => ?_) (fun v => ?_) j
    · refine Fin.lastCases ?_ (fun u => ?_) v
      · simp only [RowLine.next, snocRow, Fin.append_left, Fin.snoc_last]
        exact hG i
      · simp only [RowLine.next, snocRow, Fin.append_left, Fin.snoc_castSucc]
        exact hold (u.castAdd k)
    · refine Fin.lastCases ?_ (fun u => ?_) v
      · simp only [RowLine.next, snocRow, Fin.append_right, Fin.snoc_last]
        exact (hh i).trans (pow_le_pow_right₀ hx (by omega : a ≤ a+3))
      · simp only [RowLine.next, snocRow, Fin.append_right, Fin.snoc_castSucc]
        exact hold (Fin.natAdd k u)

/-- The exponential Gaussian operator tail pays any fixed power of width. -/
private theorem pass_op_tail (m r : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, 0 < n →
      Programs.matsLaw m n (Programs.NoRank.opBad m n) ≤ ENNReal.ofReal (C/(n : ℝ)^r) := by
  let ρ : ℝ := 81 * Real.exp (-8)
  have hp : 0 < ρ := by dsimp only [ρ]; positivity
  obtain ⟨D,hD⟩ := Programs.Univ.exists_bound_pow_mul r hp Programs.Stab.eighty_one_exp_lt_one
  refine ⟨(m : ℝ)*|D|, mul_nonneg (Nat.cast_nonneg _) (abs_nonneg _), ?_⟩
  intro n hn
  have hn₀ : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hρ : ρ^n ≤ |D|/(n : ℝ)^r := by
    apply (le_div_iff₀ (pow_pos hn₀ _)).2
    calc
      _ = (n : ℝ)^r * ρ^n := mul_comm _ _
      _ ≤ ((n : ℝ)+1)^r * ρ^n := mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ hn₀.le (le_add_of_nonneg_right zero_le_one) r) (pow_nonneg hp.le n)
      _ ≤ _ := (hD n).trans (le_abs_self _)
  refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun w _ =>
    (Programs.Stab.opNorm_bad_le m w n).trans (ENNReal.ofReal_le_ofReal hρ)).trans_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg m), mul_div_assoc]

/-- P73 (26) on the unit cube transfers to the original primitive draws at every tail order. -/
private theorem primitive_cube_power_tail {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K j r : ℕ) :
    ∃ A C : ℝ, 1 ≤ A ∧ 0 ≤ C ∧ ∀ n : ℕ, 0 < n → primitiveLaw H (d+1) n
      {z | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ ∃ i, A*(n : ℝ) < ‖P.rows K c z i‖^j} ≤
        ENNReal.ofReal (C/(n : ℝ)^r) := by
  let m := (H+1)+(d+1)
  obtain ⟨t,C,hC,hcube⟩ := rowMoment_cube P.encoded K j r (B := 1) zero_le_one
  obtain ⟨D,hD,hop⟩ := pass_op_tail m r
  refine ⟨max 1 t,D+C,le_max_left _ _,add_nonneg hD hC,?_⟩
  intro n hn
  let μ := primitiveLaw H (d+1) n
  let bad := {z : Draw H d n | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ ∃ i, max 1 t*(n : ℝ) < ‖P.rows K c z i‖^j}
  let A := {W : Programs.Idx m n → ℝ | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ t < Programs.Outer.momA j (P.encoded.rows K c n W)}
  obtain ⟨lift,hlift,hmatch⟩ := gaussian_completion H (d+1) n
  have hsub : Prod.fst ⁻¹' bad ⊆ lift ⁻¹' A := by
    rintro ⟨z,w⟩ ⟨c,hc,i,hi⟩
    refine ⟨c,hc,?_⟩
    rw [rows_of_completion P (hmatch z w)]
    apply (lt_div_iff₀ (Nat.cast_pos.mpr hn : (0 : ℝ) < n)).2
    have hsum := Finset.single_le_sum (s := Finset.univ)
      (f := fun i => (1+‖P.rows K c z i‖)^j) (fun _ _ => by positivity) (Finset.mem_univ i)
    exact (mul_le_mul_of_nonneg_right (le_max_right 1 t) (Nat.cast_nonneg n)).trans_lt
      (hi.trans_le ((pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) _).trans hsum))
  have hprob : μ bad ≤ Programs.matsLaw m n A := by
    calc
      _ = (μ.prod (Programs.matsLaw ((d+1)+1) n)) (Prod.fst ⁻¹' bad) := by
        rw [← Set.prod_univ, Measure.prod_prod, measure_univ, mul_one]
      _ ≤ _ := (measure_mono hsub).trans (hlift.measure_preimage_le A)
  exact hprob.trans ((hcube n hn).trans ((add_le_add (hop n hn) le_rfl).trans_eq (by
    rw [← ENNReal.ofReal_add (div_nonneg hD (pow_nonneg (Nat.cast_nonneg n) _))
      (div_nonneg hC (pow_nonneg (Nat.cast_nonneg n) _)), add_div])))

/-- The maximum primitive entry has at most a quadratic width cost in every moment. -/
private theorem primitive_noise_power (k : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ n : ℕ, 0 < n →
      Integrable (fun z : Draw H d n => (max 1 ‖z‖)^k) (primitiveLaw H (d+1) n) ∧
      (∫ z : Draw H d n, (max 1 ‖z‖)^k ∂primitiveLaw H (d+1) n) ≤ A*(n : ℝ)^2 := by
  classical
  let γ := gaussianReal (0 : ℝ) 1
  let b := ∫ x : ℝ, |x|^k ∂γ
  have hb : 0 ≤ b := integral_nonneg fun x => pow_nonneg (abs_nonneg x) k
  refine ⟨1+((d+1 : ℕ) + (H : ℝ))*b, by positivity, ?_⟩
  intro n hn
  let I := (Fin n × Fin (d+1)) ⊕ Programs.Idx H n
  let coord (v : I) (z : Draw H d n) := v.elim (fun j => z.1 j.1 j.2) (fun j => z.2 j)
  let μ := primitiveLaw H (d+1) n
  have hcoord (v : I) : MeasurePreserving (coord v) μ γ := by
    cases v with
    | inl j =>
      exact (measurePreserving_eval (fun _ : Fin (d+1) => γ) j.2).comp
        ((measurePreserving_eval (fun _ : Fin n => Programs.stdPi (d+1)) j.1).comp measurePreserving_fst)
    | inr j =>
      exact (measurePreserving_eval (fun _ : Programs.Idx H n => γ) j).comp measurePreserving_snd
  have hiγ : Integrable (fun x : ℝ => |x| ^ k) γ := by
    simpa only [Real.norm_eq_abs, id_eq] using
      (memLp_id_gaussianReal' (μ := 0) (v := 1) (k : ℝ≥0∞) (ENNReal.natCast_ne_top k)).integrable_norm_pow'
  have hi (v : I) : Integrable (fun z => |coord v z|^k) μ :=
    (hcoord v).integrable_comp_of_integrable hiγ
  have he (v : I) : (∫ z, |coord v z|^k ∂μ) = b := by
    have hm := integral_map (μ := μ) (φ := coord v) (f := fun x : ℝ => |x|^k)
      (hcoord v).measurable.aemeasurable ((measurable_id.abs.pow_const k).aestronglyMeasurable)
    rw [(hcoord v).map_eq] at hm
    exact hm.symm
  letI : Nonempty I := ⟨Sum.inl (⟨0,hn⟩,0)⟩
  have hpoint (z : Draw H d n) : (max 1 ‖z‖)^k ≤ 1 + ∑ v : I, |coord v z|^k := by
    obtain ⟨v,hv⟩ := Finite.exists_max (fun v : I => |coord v z|)
    have hnorm : ‖z‖ ≤ |coord v z| := max_le
      ((pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun i =>
        (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun j => hv (Sum.inl (i,j)))
      ((pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun j => hv (Sum.inr j))
    rcases le_total ‖z‖ 1 with h | h
    · rw [max_eq_left h, one_pow]
      exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => by positivity)
    · rw [max_eq_right h]
      exact (pow_le_pow_left₀ (norm_nonneg _) hnorm k).trans
        ((Finset.single_le_sum (fun u _ => pow_nonneg (abs_nonneg (coord u z)) k) (Finset.mem_univ v)).trans
          (le_add_of_nonneg_left zero_le_one))
  have hint : Integrable (fun z => 1 + ∑ v : I, |coord v z|^k) μ :=
    (integrable_const (1 : ℝ)).add (integrable_finsetSum Finset.univ fun v _ => hi v)
  have hpow : Integrable (fun z : Draw H d n => (max 1 ‖z‖)^k) μ := by
    apply hint.mono' ((measurable_const.max measurable_norm).pow_const k).aestronglyMeasurable
    exact ae_of_all _ fun z => by
      rw [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (zero_le_one.trans (le_max_left (1 : ℝ) ‖z‖)) _)]
      exact hpoint z
  refine ⟨hpow, (integral_mono hpow hint hpoint).trans ?_⟩
  rw [integral_add (integrable_const _) (integrable_finsetSum _ fun v _ => hi v),
    integral_finsetSum _ fun v _ => hi v]
  simp only [he, integral_const, probReal_univ, one_smul, Finset.sum_const, Finset.card_univ,
    I, Programs.Idx, Fintype.card_sum, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_add, Nat.cast_one, Nat.cast_mul]
  have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hn₂ : (n : ℝ) ≤ (n : ℝ)^2 := by nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (sub_nonneg.mpr hn₁)]
  nlinarith only [hn₁,hn₂,mul_nonneg (sub_nonneg.mpr hn₂) (mul_nonneg
    (show 0 ≤ (d : ℝ)+1 by positivity) hb)]

/-- Arbitrary-order unit-cube tails absorb the polynomial cost on exceptional Gaussian draws. -/
private theorem unit_cube_power {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K k : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∃ U : Draw H d n → ℝ,
      Measurable U ∧ Integrable U (primitiveLaw H (d+1) n) ∧
      (∫ z, U z ∂primitiveLaw H (d+1) n) ≤ C * n ∧ ∀ z, 1 ≤ U z ∧
        ∀ c : Rows J, ‖c‖ ≤ 1 → ∀ i, ‖P.rows K c z i‖^k ≤ U z := by
  obtain ⟨D,q,hD,hcoarse⟩ := primitive_coarse_rows P K
  let m := q*k
  let r := 2*m+2
  obtain ⟨B₀,hB₀,hraw⟩ := primitive_noise_power (H := H) (d := d) (2*m)
  obtain ⟨A,C,hA,hC,htail⟩ := primitive_cube_power_tail P K k r
  have hD₀ : 0 ≤ D := by linarith
  let B₁ := D^(2*m)*B₀
  have hB₁ : 0 ≤ B₁ := mul_nonneg (pow_nonneg hD₀ _) hB₀
  refine ⟨A+B₁+C, by linarith, ?_⟩
  intro n hn
  let μ := primitiveLaw H (d+1) n
  let Z := fun z : Draw H d n => max 1 ‖z‖
  let X := fun z : Draw H d n => (D*(n : ℝ))*Z z
  let S := {z : Draw H d n | ∃ c : Rows J, ‖c‖ ≤ 1 ∧ ∃ i, A*(n : ℝ) < ‖P.rows K c z i‖^k}
  let T := toMeasurable μ S
  have hT : MeasurableSet T := measurableSet_toMeasurable _ _
  have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hn₀ : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have hnr := pow_pos hn₀ r
  let s := (n : ℝ)^r
  let I := T.indicator (fun _ => (1 : ℝ))
  let U := fun z => A*n + (X z)^(2*m)/s + s * I z
  have hX : Measurable X := measurable_const.mul (measurable_const.max measurable_norm)
  have hI : Measurable I := measurable_const.indicator hT
  have hI₀ (z) : 0 ≤ I z := by
    by_cases hz : z ∈ T <;> simp [I,hz]
  have hX₀ (z) : 0 ≤ X z := mul_nonneg (mul_nonneg hD₀ hn₀.le) (zero_le_one.trans (le_max_left _ _))
  have hU₀ (z) : A*n ≤ U z := by
    dsimp only [U]
    linarith only [div_nonneg (pow_nonneg (hX₀ z) (2*m)) hnr.le, mul_nonneg hnr.le (hI₀ z)]
  obtain ⟨hiZ,hEZ⟩ := hraw n hn
  have hpow (z) : X z^(2*m) = (D*(n : ℝ))^(2*m)*Z z^(2*m) := mul_pow _ _ _
  have hiX : Integrable (fun z => X z^(2*m)) μ := by
    simpa only [hpow] using hiZ.const_mul ((D*(n : ℝ))^(2*m))
  have hEX : (∫ z, X z^(2*m) ∂μ) ≤ B₁*s := by
    simp_rw [hpow]
    rw [integral_const_mul]
    calc
      _ ≤ (D*(n : ℝ))^(2*m)*(B₀*(n : ℝ)^2) :=
        mul_le_mul_of_nonneg_left hEZ (pow_nonneg (mul_nonneg hD₀ hn₀.le) _)
      _ = _ := by simp only [B₁,s,r,pow_add,mul_pow]; ring
  have hiI : Integrable I μ := (integrable_const (1 : ℝ)).indicator hT
  have hET : μ.real T ≤ C/s := by
    rw [Measure.real, measure_toMeasurable]
    simpa only [ENNReal.toReal_ofReal (div_nonneg hC hnr.le)] using
      ENNReal.toReal_mono ENNReal.ofReal_ne_top (htail n hn)
  refine ⟨U, (measurable_const.add ((hX.pow_const _).div_const _)).add (measurable_const.mul hI),
    ((integrable_const _).add (hiX.div_const _)).add (hiI.const_mul _), ?_, ?_⟩
  · change (∫ z, A*n + X z^(2*m)/s + s * I z ∂μ) ≤ _
    rw [integral_add (f := fun z => A*n + X z^(2*m)/s) (g := fun z => s * I z)
        ((integrable_const _).add (hiX.div_const _)) (hiI.const_mul _),
      integral_add (f := fun _ => A*n) (g := fun z => X z^(2*m)/s)
        (integrable_const _) (hiX.div_const _), integral_div, integral_const_mul s,
      integral_const, probReal_univ, one_smul, show (∫ z, I z ∂μ) = μ.real T by
        simpa only [I, smul_eq_mul, mul_one] using integral_indicator_const (μ := μ) (1 : ℝ) hT]
    have h₁ : (∫ z, X z^(2*m) ∂μ)/s ≤ B₁ := (div_le_iff₀ hnr).2 hEX
    have h₂ : s * μ.real T ≤ C := by
      rw [mul_comm]
      exact (le_div_iff₀ hnr).1 hET
    nlinarith only [h₁,h₂,mul_nonneg (add_nonneg hB₁ hC) (sub_nonneg.mpr hn₁)]
  · intro z
    refine ⟨(one_le_mul_of_one_le_of_one_le hA hn₁).trans (hU₀ z),?_⟩
    intro c hc i
    by_cases hz : z ∈ T
    · have hZ : 1 ≤ Z z := le_max_left _ _
      have hDn : 1 ≤ D*(n : ℝ) := one_le_mul_of_one_le_of_one_le (by linarith) hn₁
      have hxDn : D*(n : ℝ) ≤ X z := le_mul_of_one_le_right (mul_nonneg hD₀ hn₀.le) hZ
      have hxZ : Z z ≤ X z := le_mul_of_one_le_left (zero_le_one.trans hZ) hDn
      have he := hcoarse n hn z c (X z)
        ((le_mul_of_one_le_right hD₀ hn₁).trans hxDn)
        ((le_mul_of_one_le_left hn₀.le (by linarith : 1 ≤ D)).trans hxDn)
        ((le_max_right _ _).trans hxZ) (hc.trans (hZ.trans hxZ)) i
      have hval : ‖P.rows K c z i‖^k ≤ X z^m := by
        simpa only [m,pow_mul] using pow_le_pow_left₀ (norm_nonneg _) he k
      have ham : X z^m ≤ X z^(2*m)/s + s := by
        rw [show X z^(2*m) = (X z^m)^2 by rw [← pow_mul, Nat.mul_comm]]
        have h' : X z^m*s ≤ (X z^m)^2 + s*s := by
          nlinarith only [sq_nonneg (X z^m-s),sq_nonneg (X z^m),sq_nonneg s]
        calc
          _ ≤ ((X z^m)^2 + s*s)/s := (le_div_iff₀ hnr).2 h'
          _ = _ := by rw [add_div, mul_div_cancel_right₀ _ hnr.ne']
      dsimp only [U,I]
      rw [Set.indicator_of_mem hz,mul_one]
      linarith only [hval,ham,mul_nonneg (zero_le_one.trans hA) hn₀.le]
    · exact (le_of_not_gt fun he => hz ((subset_toMeasurable μ S) ⟨c,hc,i,he⟩)).trans (hU₀ z)

open private CutoffProgram.w from TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

/-- Reciprocal cutoff slots make the constant polynomial in the radius of the signal cube. -/
private theorem primitive_box_power {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K k : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ V : Draw H d n → ℝ, Measurable V ∧ Integrable V (primitiveLaw H (d+1) n) ∧
        (∫ z, V z ∂primitiveLaw H (d+1) n) ≤ (n : ℝ)*(C*(1+2*R)^q) ∧ ∀ z, 1 ≤ V z ∧
          ∀ c : Rows J, ‖c‖ ≤ R → ∀ i, ‖P.rows K c z i‖^k ≤ V z := by
  classical
  let Q := Classical.choice (cutoffProgram_exists P)
  let e := (∑ b : Fin K, CutoffProgram.w Q b.val)+1
  let t := e*(k+1)
  have ht : 0 < t := Nat.mul_pos (Nat.succ_pos _) (Nat.succ_pos _)
  choose A hA ha using fun b : Fin (K+1) => unit_cube_power Q.program b.val t
  let C : ℝ := 1 + ∑ b, A b
  have hC : 0 ≤ C := add_nonneg zero_le_one (Finset.sum_nonneg fun b _ => hA b)
  refine ⟨C,t,hC,?_⟩
  intro n hn R hR
  choose U hUm hUi hUE hU using fun b => ha b n hn
  let S (z : Draw H d n) := 1 + ∑ b, U b z
  let F := (1+2*R)^t
  have hFR : 1 ≤ 1+2*R := by linarith
  have hF : 1 ≤ F := one_le_pow₀ hFR
  have hS (z) : 1 ≤ S z := le_add_of_nonneg_right (Finset.sum_nonneg
    fun b _ => zero_le_one.trans (hU b z).1)
  have hSi : Integrable S (primitiveLaw H (d+1) n) := (integrable_const _).add (integrable_finsetSum _ fun b _ => hUi b)
  refine ⟨fun z => F*S z, measurable_const.mul (measurable_const.add
    (Finset.measurable_sum _ fun b _ => hUm b)), hSi.const_mul _, ?_, ?_⟩
  · have hsum := Finset.sum_le_sum (s := Finset.univ) (fun b _ => hUE b)
    have hES : (∫ z, S z ∂primitiveLaw H (d+1) n) ≤ C*n := by
      dsimp only [S]
      rw [integral_add (integrable_const _) (integrable_finsetSum _ fun b _ => hUi b),
        integral_finsetSum _ fun b _ => hUi b, integral_const, probReal_univ, one_smul]
      simp only [C,add_mul,one_mul,Finset.sum_mul]
      exact add_le_add (by exact_mod_cast hn : 1 ≤ (n : ℝ)) hsum
    rw [integral_const_mul]
    exact (mul_le_mul_of_nonneg_left hES (zero_le_one.trans hF)).trans_eq (by dsimp only [F]; ring)
  · intro z
    refine ⟨one_le_mul_of_one_le_of_one_le hF (hS z),?_⟩
    intro c hc i
    let y := S z ^ (t : ℝ)⁻¹
    have hy : 1 ≤ y := Real.one_le_rpow (hS z) (inv_nonneg.mpr (Nat.cast_nonneg _))
    have hyp : y^t = S z := by
      exact Real.rpow_inv_natCast_pow (zero_le_one.trans (hS z)) ht.ne'
    let j := ⌈R*y⌉₊
    let a := (j : ℝ)+1
    have hRy := Nat.le_ceil (R*y)
    have haR : R ≤ a := (le_mul_of_one_le_right (zero_le_one.trans hR) hy).trans (by dsimp [a,j]; linarith)
    have hay : y ≤ a := (le_mul_of_one_le_left (zero_le_one.trans hy) hR).trans (by dsimp [a,j]; linarith)
    have ha₁ := hR.trans haR
    have hap := zero_lt_one.trans_le ha₁
    have ha' : a ≤ (1+2*R)*y := by
      have hlt := Nat.ceil_lt_add_one (mul_nonneg (zero_le_one.trans hR) (zero_le_one.trans hy))
      dsimp only [a,j]
      nlinarith only [hlt,hy,mul_nonneg (sub_nonneg.mpr hR) (zero_le_one.trans hy)]
    let v : Rows (J+1) := Fin.cons a⁻¹ (fun b => c b/a)
    have hv : ‖v‖ ≤ 1 := by
      apply (pi_norm_le_iff_of_nonneg zero_le_one).2
      intro b
      refine Fin.cases ?_ (fun b => ?_) b
      · simp only [v,Fin.cons_zero,Real.norm_eq_abs,abs_of_pos (inv_pos.mpr hap)]
        simpa only [one_div, inv_one] using one_div_le_one_div_of_le zero_lt_one ha₁
      · simp only [v,Fin.cons_succ,Real.norm_eq_abs,abs_div,abs_of_pos hap]
        exact (div_le_one hap).2 (((norm_le_pi_norm c b).trans hc).trans haR)
    have hbnd (m : ℕ) (hm : m ≤ K) (u : Fin n) : ‖Q.program.rows m v z u‖ ≤ a := by
      let b : Fin (K+1) := ⟨m,Nat.lt_succ_of_le hm⟩
      have hterm := Finset.single_le_sum (f := fun b => U b z) (fun b _ => zero_le_one.trans (hU b z).1)
        (Finset.mem_univ b)
      have hpow : ‖Q.program.rows m v z u‖^t ≤ y^t := by
        rw [hyp]
        exact ((hU b z).2 v hv u).trans (hterm.trans (le_add_of_nonneg_left zero_le_one))
      exact ((pow_le_pow_iff_left₀ (norm_nonneg _) (zero_le_one.trans hy) ht.ne').1 hpow).trans hay
    have hrow := Q.rows_eq j v (by simp [v,a]) (hv.trans ha₁) z K hbnd i
    have hdecode : (fun b : Fin J => ((j : ℝ)+1)*v b.succ) = c := by
      funext b
      change a*(c b/a) = c b
      field_simp [hap.ne']
    rw [hdecode] at hrow
    have hnorm : ‖P.rows K c z i‖ ≤ a^e := by
      rw [hrow]
      apply (pi_norm_le_iff_of_nonneg (pow_nonneg hap.le _)).2
      let w := Q.program.rows K v z i
      have term (b : Fin K) (u : Fin (K+K)) : |a^(CutoffProgram.w Q b.val)*w u| ≤ a^e := by
        rw [abs_mul,abs_of_nonneg (pow_nonneg hap.le _)]
        exact (mul_le_mul (pow_le_pow_right₀ ha₁ (Finset.single_le_sum
          (f := fun b : Fin K => CutoffProgram.w Q b.val) (fun _ _ => Nat.zero_le _) (Finset.mem_univ b)))
          ((norm_le_pi_norm w u).trans (hbnd K le_rfl i)) (abs_nonneg _) (pow_nonneg hap.le _)).trans_eq
            (pow_succ _ _).symm
      intro u
      refine Fin.addCases (fun b => ?_) (fun b => ?_) u
      · simpa only [unpackRow,Fin.addCases_left,Real.norm_eq_abs] using term b (b.castAdd K)
      · simpa only [unpackRow,Fin.addCases_right,Real.norm_eq_abs] using term b (Fin.natAdd K b)
    calc
      ‖P.rows K c z i‖^k ≤ (a^e)^k := pow_le_pow_left₀ (norm_nonneg _) hnorm k
      _ ≤ a^t := by rw [← pow_mul]; exact pow_le_pow_right₀ ha₁ (Nat.mul_le_mul_left e (Nat.le_succ k))
      _ ≤ ((1+2*R)*y)^t := pow_le_pow_left₀ hap.le ha' t
      _ = F*S z := by rw [mul_pow,hyp]

/-- One integrable bound covers the scalar cube, every primitive row, and the initial transposes. -/
private theorem pass_program_envelope {J : ℕ} (P : PrimitiveProgram H (d+1) J) (K k : ℕ)
    (hi : p.InitStable) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ M : Draw H d n → ℝ, Integrable (fun z => M z^k) (primitiveLaw H (d+1) n) ∧
        (∫ z, M z^k ∂primitiveLaw H (d+1) n) ≤ (n : ℝ)*(C*(1+2*R)^q) ∧
        ∀ z, 2 ≤ M z ∧ max R (B : ℝ) ≤ M z ∧
          (∀ m : Fin H, Programs.Stab.OpNormLe (fun i j => initial p z (.middle m j i)) (M z)) ∧
          ∀ c : Rows J, ‖c‖ ≤ R → ∀ i, ‖P.rows K c z i‖ ≤ M z := by
  let t := k+1
  obtain ⟨C,q,hC,hP⟩ := primitive_box_power P K t
  obtain ⟨A,hA⟩ := Programs.Univ.integral_theta_pow_le (M := H) Programs.Univ.subG_gaussian
    Programs.Univ.hasSubgaussianMGF_gaussian (C₀ := 8) (by norm_num) (by norm_num) t
  let D := ((B : ℝ)+3)^t
  have hD : 0 ≤ D := pow_nonneg (by positivity) _
  refine ⟨D+|A|+C,max t q,by positivity,?_⟩
  intro n hn R hR
  let μ := primitiveLaw H (d+1) n
  let θ (z : Draw H d n) := Programs.Univ.Theta 8 n z.2
  let base := R+2+(B : ℝ)
  have hb : 1 ≤ base := by dsimp [base]; linarith [Nat.cast_nonneg (α := ℝ) B]
  let F := (1+2*R)^(max t q)
  have hR' : 1 ≤ 1+2*R := by linarith
  have hF : 1 ≤ F := one_le_pow₀ hR'
  have hbR : base^t ≤ D*F := calc
    _ ≤ (((B : ℝ)+3)*(1+2*R))^t := pow_le_pow_left₀ (zero_le_one.trans hb) (by
      dsimp [base]
      nlinarith only [hR, mul_nonneg (Nat.cast_nonneg (α := ℝ) B) (zero_le_one.trans hR)]) _
    _ ≤ _ := by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hR' (le_max_left t q)) hD
  obtain ⟨V,hVm,hVi,hEV,hV⟩ := hP n hn R hR
  let Y := fun z => (base^t + θ z^t) + V z
  let M := fun z => Y z ^ (t : ℝ)⁻¹
  have hθ (z : Draw H d n) : 1 ≤ θ z := Programs.Univ.one_le_Theta (by norm_num) n z.2
  have hx (z) : 1 ≤ Y z := by
    dsimp only [Y]
    linarith only [one_le_pow₀ hb (n := t),pow_nonneg (zero_le_one.trans (hθ z)) t,(hV z).1]
  have hm (z) : 1 ≤ M z := Real.one_le_rpow (hx z) (inv_nonneg.mpr (Nat.cast_nonneg _))
  have he (z) : M z^t = Y z := by
    exact Real.rpow_inv_natCast_pow (zero_le_one.trans (hx z)) (Nat.succ_ne_zero k)
  have hle (z) : M z^k ≤ Y z := (pow_le_pow_right₀ (hm z) (Nat.le_succ k)).trans_eq (he z)
  have hθm : Measurable θ := (Programs.Univ.measurable_theta _).comp measurable_snd
  have hθi : Integrable (fun z => θ z^t) μ := (hA n).1.comp_snd _
  have hθE : (∫ z, θ z^t ∂μ) ≤ A := by
    have hs := integral_fun_snd (μ := Measure.pi fun _ : Fin n => Programs.stdPi (d+1))
      (ν := Programs.matsLaw H n) (fun W => Programs.Univ.Theta 8 n W^t)
    rw [probReal_univ, one_smul] at hs
    exact hs.trans_le (hA n).2
  have hYi : Integrable Y μ := ((integrable_const _).add hθi).add hVi
  have hYm : Measurable Y := (measurable_const.add (hθm.pow_const _)).add hVm
  have hMi : Integrable (fun z => M z^k) μ := hYi.mono'
    ((hYm.pow_const ((t : ℝ)⁻¹)).pow_const k).aestronglyMeasurable (ae_of_all _ fun z => by
      simpa only [Real.norm_eq_abs,abs_of_nonneg (pow_nonneg (zero_le_one.trans (hm z)) k)] using hle z)
  refine ⟨M,hMi,(integral_mono hMi hYi hle).trans ?_,?_⟩
  · change (∫ z, base^t+θ z^t+V z ∂μ) ≤ _
    rw [integral_add (f := fun z => base^t+θ z^t) (g := V) ((integrable_const _).add hθi) hVi,
      integral_add (f := fun _ => base^t) (g := fun z => θ z^t) (integrable_const _) hθi,
      integral_const,probReal_univ,one_smul]
    have hn₁ : 1 ≤ (n : ℝ) := by exact_mod_cast hn
    have hbase := hbR.trans (le_mul_of_one_le_left (mul_nonneg hD (zero_le_one.trans hF)) hn₁)
    have htheta := hθE.trans ((le_abs_self A).trans (le_mul_of_one_le_left (abs_nonneg A)
      (one_le_mul_of_one_le_of_one_le hn₁ hF)))
    have hV' := hEV.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ hR' (le_max_right t q)) hC) (Nat.cast_nonneg n))
    change _ ≤ (n : ℝ)*((D+|A|+C)*F)
    linarith only [hbase,htheta,hV']
  · intro z
    have root {x : ℝ} (hx₀ : 0 ≤ x) (h : x^t ≤ Y z) : x ≤ M z :=
      (pow_le_pow_iff_left₀ hx₀ (zero_le_one.trans (hm z)) (Nat.succ_ne_zero k)).1 (h.trans_eq (he z).symm)
    have hbase : base ≤ M z := root (zero_le_one.trans hb) (by
      dsimp only [Y]; linarith only [pow_nonneg (zero_le_one.trans (hθ z)) t,(hV z).1])
    have htM : θ z ≤ M z := root (zero_le_one.trans (hθ z)) (by
      dsimp only [Y]; linarith only [pow_nonneg (zero_le_one.trans hb) t,(hV z).1])
    have hnB := Nat.cast_nonneg (α := ℝ) B
    refine ⟨(by dsimp [base] at hbase; linarith),max_le (by dsimp [base] at hbase; linarith)
      (by dsimp [base] at hbase; linarith),?_,?_⟩
    · intro m v
      have hop := Programs.Stab.opNormLe_transpose (Programs.Univ.opNormLe_theta (by norm_num : (0 : ℝ) ≤ 8) z.2 m)
      have heq (i j : Fin n) : initial p z (.middle m j i) = Programs.blk z.2 m j i / √(n : ℝ) := by
        have hinit : initial p z (.middle m j i) = (n : ℝ)^(-(1/2) : ℝ)*z.2 (m,j,i) :=
          initial_matrix_eq p hi z m false j i
        rw [hinit, Real.rpow_neg (Nat.cast_nonneg n), ← Real.sqrt_eq_rpow]
        change (√(n : ℝ))⁻¹ * z.2 (m,j,i) = z.2 (m,j,i) / √(n : ℝ)
        rw [div_eq_mul_inv,mul_comm]
      simp_rw [heq]
      exact (hop v).trans (mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ (zero_le_one.trans (hθ z)) htM 2) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    · intro c hc i
      exact root (norm_nonneg _) (((hV z).2 c hc i).trans
        (le_add_of_nonneg_left (add_nonneg (pow_nonneg (zero_le_one.trans hb) _)
          (pow_nonneg (zero_le_one.trans (hθ z)) _))))

/-- Hidden adjoints can change through either a hidden update or the normalized readout. -/
private def hiddenFreeze : ℝ :=
  min p.r (p.c (Fin.last (H+1)) - p.b (Fin.last (H+1)))

/-- The reverse recursion visits the gate of layer H − j at its j-th step. -/
private def passGate {n : ℕ} (W : Weights H d n) (j : ℕ) (b : Fin B) (i : Fin n) : ℝ :=
  deriv E.φ (preact E.φ E.data W (H-j) b i)

/-- Local forcing terms for the reverse pass, before propagation through the frozen transposes. -/
private structure PassSources {n : ℕ} (W W₀ : Weights H d n) (M : ℝ) : Prop where
  ordinary : ∀ b back e, |E.jacobianFactor p W b back e| ≤ M ∧
    |E.jacobianFactor p W₀ b back e| ≤ M
  forward : ∀ (b : Fin B) (e : Edge H d n), (n : ℝ)^(freezeLoss p e.layer) *
    |E.jacobianFactor p W b false e - E.jacobianFactor p W₀ b false e| ≤ M
  readout : ∀ i, |(n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
    (W (.output i) - W₀ (.output i)))| ≤ M
  gate : ∀ j ≤ H, ∀ b i, |E.passGate W j b i| ≤ M
  gateDrift : ∀ j ≤ H, ∀ b i, |(n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
    upstream E.φ E.data W₀ j b i) * (E.passGate W j b i - E.passGate W₀ j b i)| ≤ M
  matrix : ∀ m : Fin H, Programs.Stab.OpNormLe (fun i v => W₀ (.middle m v i)) M
  update : ∀ j (hj : j < H) b i,
    |∑ v, (n : ℝ)^(hiddenFreeze p) * (W (.middle ⟨H-1-j, by omega⟩ v i) -
      W₀ (.middle ⟨H-1-j, by omega⟩ v i)) * ((n : ℝ)^p.outInit *
      upstream E.φ E.data W j b v * E.passGate W j b v)| ≤ M

/-- A diagonal gate and an additive row source cost at most two powers of the common bound. -/
private theorem pass_budget_step {M N : ℝ} (hM : 2 ≤ M) (hN : 0 ≤ N) (a : ℕ) :
    M * (N * M^a) + N * M ≤ N * M^(a+2) := by
  have h₁ : 1 ≤ M := by linarith
  have h₀ := zero_le_one.trans h₁
  have hterm : M ≤ M^(a+1) := by
    rw [pow_succ]
    simpa only [one_mul] using mul_le_mul_of_nonneg_right (one_le_pow₀ h₁ (n := a)) h₀
  calc
    _ = N * (M^(a+1) + M) := by rw [pow_succ]; ring
    _ ≤ N * (M^(a+1) * 2) := mul_le_mul_of_nonneg_left (by linarith only [hterm]) hN
    _ ≤ N * M^(a+2) := by
      rw [pow_succ M (a+1)]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hM (pow_nonneg h₀ _)) hN

/-- The executed adjoint error is propagated in Euclidean norm even for reused matrix draws. -/
private theorem pass_sensitivity_l2 {n : ℕ} {W W₀ : Weights H d n} {M : ℝ}
    (hM : 2 ≤ M) (h : E.PassSources p W W₀ M) (b : Fin B) (v : Fin (H+1)) :
    ProgramsAS.l2 (fun i => (n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
      (sensitivity E.φ E.data W v.val b i - sensitivity E.φ E.data W₀ v.val b i))) ≤
      √(n : ℝ) * M^(4*H+3) := by
  let σ := (n : ℝ)^(hiddenFreeze p)
  let τ := (n : ℝ)^p.outInit
  let U (A : Weights H d n) (j : ℕ) := upstream E.φ E.data A j b
  let du (j : ℕ) := fun i => σ * (τ * (U W j i - U W₀ j i))
  let ds (j : ℕ) := fun i => σ * (τ * (U W j i * E.passGate W j b i -
    U W₀ j i * E.passGate W₀ j b i))
  have h₁ : 1 ≤ M := by linarith
  have h₀ := zero_le_one.trans h₁
  have hsqrt := Real.sqrt_nonneg (n : ℝ)
  have gateStep (j : ℕ) (hj : j ≤ H) :
      ProgramsAS.l2 (ds j) ≤ M * ProgramsAS.l2 (du j) + √(n : ℝ) * M := by
    let A := fun i => E.passGate W j b i * du j i
    let G := fun i => σ * (τ * U W₀ j i) * (E.passGate W j b i - E.passGate W₀ j b i)
    have he : ds j = A + G := by
      funext i
      dsimp only [ds, A, G, du, Pi.add_apply]
      ring
    have hA : ProgramsAS.l2 A ≤ M * ProgramsAS.l2 (du j) := by
      calc
        _ ≤ ProgramsAS.l2 (fun i => M * |du j i|) := ProgramsAS.l2_mono (fun i => by
          rw [show |A i| = |E.passGate W j b i| * |du j i| from abs_mul _ _]
          exact mul_le_mul_of_nonneg_right (h.gate j hj b i) (abs_nonneg _))
        _ = _ := by rw [ProgramsAS.l2_const_mul, abs_of_nonneg h₀, ProgramsAS.l2_abs]
    rw [he]
    exact (ProgramsAS.l2_add_le A G).trans (add_le_add hA
      (ProgramsAS.l2_le_of_abs_le (v := G) (h.gateDrift j hj b)))
  have ub (j : ℕ) (hj : j ≤ H) : ProgramsAS.l2 (du j) ≤ √(n : ℝ) * M^(4*j+1) := by
    induction j with
    | zero => simpa only [Nat.mul_zero, Nat.zero_add, pow_one] using
        (ProgramsAS.l2_le_of_abs_le (v := du 0) h.readout)
    | succ j ih =>
      have hj' : j < H := hj
      let m : Fin H := ⟨H-1-j, by omega⟩
      let A := fun i => ∑ w, W₀ (.middle m w i) * ds j w
      let F := fun i => ∑ w, σ * (W (.middle m w i) - W₀ (.middle m w i)) *
        (τ * U W j w * E.passGate W j b w)
      have he : du (j+1) = A + F := by
        funext i
        simp only [du, U, upstream, dif_pos hj', Ops.linearT_apply, mul_one, Pi.add_apply,
          A, F, ds, passGate, ← Finset.sum_sub_distrib, Finset.mul_sum, ← Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro w _
        dsimp only [m, U]
        ring
      have hs := (gateStep j hj'.le).trans ((add_le_add_left
        (mul_le_mul_of_nonneg_left (ih hj'.le) h₀) _).trans
          (pass_budget_step hM hsqrt (4*j+1)))
      have hA := ProgramsAS.l2_mulVec_le h₀ (h.matrix m) (ds j)
      have hF := ProgramsAS.l2_le_of_abs_le (v := F) (h.update j hj' b)
      rw [he]
      calc
        _ ≤ ProgramsAS.l2 A + ProgramsAS.l2 F := ProgramsAS.l2_add_le _ _
        _ ≤ M * (√(n : ℝ) * M^(4*j+1+2)) + √(n : ℝ) * M :=
          add_le_add (hA.trans (mul_le_mul_of_nonneg_left hs h₀)) hF
        _ ≤ _ := by
          simpa only [show 4*j+1+2+2 = 4*(j+1)+1 by omega] using
            pass_budget_step hM hsqrt (4*j+1+2)
  let j := H-v.val
  have hj : j ≤ H := Nat.sub_le _ _
  have hv : H-j = v.val := by dsimp [j]; omega
  have he : (fun i => σ * (τ * (sensitivity E.φ E.data W v.val b i -
      sensitivity E.φ E.data W₀ v.val b i))) = ds j := by
    simp only [ds, U, passGate, hv, sensitivity]
    rfl
  change ProgramsAS.l2 (fun i => σ * (τ * (sensitivity E.φ E.data W v.val b i -
    sensitivity E.φ E.data W₀ v.val b i))) ≤ _
  rw [he]
  exact (gateStep j hj).trans ((add_le_add_left (mul_le_mul_of_nonneg_left (ub j hj) h₀) _).trans
    ((pass_budget_step hM hsqrt (4*j+1)).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_right₀ h₁ (show 4*j+1+2 ≤ 4*H+3 by omega)) hsqrt)))

/-- Combining all reverse depths costs only the number of passes, columns, and layers. -/
private theorem pass_error_rows {n J : ℕ} (U : Fin J → Weights H d n) (W₀ : Weights H d n)
    {M : ℝ} (hM : 2 ≤ M) (hg : p.InitFaithful) (h : ∀ u, E.PassSources p (U u) W₀ M) :
    let N := (Fintype.card (Fin J × Fin B × Fin (H+1)) : ℝ) + 1
    ∃ D : Rows n, (∀ i, 1 ≤ D i) ∧ (∑ i, D i^2) ≤ (n : ℝ) * (N * M^(4*H+3))^2 ∧
      ∀ (u : Fin J) (b : Fin B) (back : Bool) (e : Edge H d n), (n : ℝ)^(freezeLoss p e.layer) *
        |E.jacobianFactor p (U u) b back e - E.jacobianFactor p W₀ b back e| ≤ edgeRowMax D e := by
  classical
  let I := Fin J × Fin B × Fin (H+1)
  let f (v : I) (i : Fin n) := (n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit *
    (sensitivity E.φ E.data (U v.1) v.2.2.val v.2.1 i - sensitivity E.φ E.data W₀ v.2.2.val v.2.1 i))
  let K := M^(4*H+3)
  let D (i : Fin n) := √(M^2 + ∑ v : I, f v i ^ 2)
  have hm : 1 ≤ M := by linarith
  have hm₀ := zero_le_one.trans hm
  have hK : M ≤ K := by
    simpa only [pow_one] using pow_le_pow_right₀ hm (show 1 ≤ 4*H+3 by omega)
  have hsum (i : Fin n) : 0 ≤ ∑ v : I, f v i^2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hD (i : Fin n) : M ≤ D i := Real.le_sqrt_of_sq_le (le_add_of_nonneg_right (hsum i))
  have hf (v : I) (i : Fin n) : |f v i| ≤ D i := by
    apply Real.le_sqrt_of_sq_le
    rw [sq_abs]
    exact (Finset.single_le_sum (fun a _ => sq_nonneg (f a i)) (Finset.mem_univ v)).trans
      (le_add_of_nonneg_left (sq_nonneg M))
  have henergy (v : I) : (∑ i, f v i^2) ≤ (n : ℝ)*K^2 := by
    have hb := E.pass_sensitivity_l2 p hM (h v.1) v.2.1 v.2.2
    have hs := pow_le_pow_left₀ (ProgramsAS.l2_nonneg (f v)) hb 2
    rw [ProgramsAS.l2, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _), mul_pow,
      Real.sq_sqrt (Nat.cast_nonneg n)] at hs
    exact hs
  refine ⟨D, fun i => hm.trans (hD i), ?_, ?_⟩
  · have hsq (i : Fin n) : D i^2 = M^2 + ∑ v : I, f v i^2 :=
      Real.sq_sqrt (add_nonneg (sq_nonneg M) (hsum i))
    rw [Finset.sum_congr rfl (fun i _ => hsq i), Finset.sum_add_distrib, Finset.sum_comm (s := Finset.univ)
      (t := (Finset.univ : Finset I)) (f := fun i v => f v i ^ 2)]
    have htotal := Finset.sum_le_sum (s := (Finset.univ : Finset I)) (fun v _ => henergy v)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at htotal ⊢
    have hnum : 0 ≤ (Fintype.card I : ℝ) := Nat.cast_nonneg _
    have hcoeff : (Fintype.card I : ℝ)+1 ≤ ((Fintype.card I : ℝ)+1)^2 := by nlinarith [sq_nonneg (Fintype.card I : ℝ)]
    calc
      _ ≤ (n : ℝ)*K^2 + (Fintype.card I : ℝ)*((n : ℝ)*K^2) :=
        add_le_add (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hm₀ hK 2) (Nat.cast_nonneg n)) htotal
      _ = (n : ℝ)*(((Fintype.card I : ℝ)+1)*K^2) := by ring
      _ ≤ (n : ℝ)*(((Fintype.card I : ℝ)+1)*K)^2 := by
        rw [mul_pow]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hcoeff (sq_nonneg K)) (Nat.cast_nonneg n)
  · intro u b back e
    have heM (a : Edge H d n) : M ≤ edgeRowMax D a := by
      cases a with
      | input i _ => exact hD i
      | middle _ i j => exact (hD i).trans (le_max_left _ _)
      | output i => exact hD i
    cases back with
    | false => exact ((h u).forward b e).trans (heM e)
    | true =>
      have hidden (v : Fin (H+1)) (i : Fin n) :
          (n : ℝ)^(freezeLoss p v.castSucc) *
            |(n : ℝ)^(p.d v.castSucc - p.a v.castSucc) * sensitivity E.φ E.data (U u) v.val b i -
             (n : ℝ)^(p.d v.castSucc - p.a v.castSucc) * sensitivity E.φ E.data W₀ v.val b i| ≤ D i := by
        have he : p.d v.castSucc - p.a v.castSucc = p.outInit := by rw [hg.1]; ring
        rw [freezeLoss, if_neg (Fin.castSucc_ne_last v), he, ← mul_sub]
        simpa only [f, hiddenFreeze, abs_mul, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)] using
          hf (u,b,v) i
      cases e with
      | input i j => exact hidden 0 i
      | middle v i j => exact (hidden v.succ i).trans (le_max_left _ _)
      | output i =>
        simp only [jacobianFactor, if_true, sub_self, abs_zero, mul_zero]
        exact hm₀.trans (hD i)

private inductive PassSite (H d B : ℕ) where
  | data (b : Fin B) (j : Fin d)
  | feature (old : Bool) (v : Fin (H+1)) (b : Fin B)
  | forwardChange (v : Fin (H+1)) (b : Fin B)
  | adjoint (old : Bool) (v : Fin (H+1)) (b : Fin B)
  | readout
  | gate (v : Fin (H+1)) (b : Fin B)
  | gateChange (v : Fin (H+1)) (b : Fin B)
  | transposeUpdate (v : Fin H) (b : Fin B)
  deriving Fintype

/-- Each site is an ordinary row expression, including a PL majorant for the scaled gate error. -/
private def passValue (L : ℝ) (q : ℕ) {n : ℕ} (W W₀ : Weights H d n) (i : Fin n) :
    PassSite H d B → ℝ
  | .data b j => E.data b j
  | .feature old v b => E.feature true v (if old then W₀ else W) i b
  | .forwardChange v b => (n : ℝ)^p.r * (E.feature true v W i b - E.feature true v W₀ i b)
  | .adjoint old v b => (n : ℝ)^p.outInit * sensitivity E.φ E.data (if old then W₀ else W) v.val b i
  | .readout => (n : ℝ)^(hiddenFreeze p) * ((n : ℝ)^p.outInit * (W (.output i)-W₀ (.output i)))
  | .gate v b => deriv E.φ (preact E.φ E.data W v.val b i)
  | .gateChange v b =>
      let x := preact E.φ E.data W v.val b i
      let y := preact E.φ E.data W₀ v.val b i
      |L| * (1+|x|+|y|)^q * ((n : ℝ)^(hiddenFreeze p)*(x-y)) *
        ((n : ℝ)^p.outInit * upstream E.φ E.data W₀ (H-v.val) b i)
  | .transposeUpdate v b => ∑ j, (n : ℝ)^(hiddenFreeze p) *
      (W (.middle v j i)-W₀ (.middle v j i)) * ((n : ℝ)^p.outInit * sensitivity E.φ E.data W v.succ.val b j)

/-- The scaled transpose acts on the current adjoint, and the gate comparison uses only its PL modulus. -/
private theorem pass_sources_of_values {n : ℕ} (hn : 0 < n) (hg : p.InitFaithful)
    {L : ℝ} {q : ℕ} (hL : Limits.PLn (fun z : Rows 1 => deriv E.φ (z 0)) L q)
    (W W₀ : Weights H d n) {M : ℝ} (hM : 2 ≤ M)
    (hop : ∀ v : Fin H, Programs.Stab.OpNormLe (fun i j => W₀ (.middle v j i)) M)
    (h : ∀ i s, |E.passValue p L q W W₀ i s| ≤ M) : E.PassSources p W W₀ M := by
  have he (v : Fin (H+1)) : p.d v.castSucc - p.a v.castSucc = p.outInit := by rw [hg.1]; ring
  have hread : p.d (Fin.last (H+1)) - p.a (Fin.last (H+1)) = 0 := sub_eq_zero.mpr hg.2
  have hM₀ : 0 ≤ M := by linarith
  constructor
  · intro b back e
    cases back <;> cases e with
    | input i j =>
      first
      | exact ⟨h i (.data b j), h i (.data b j)⟩
      | simp only [jacobianFactor, if_true, Edge.layer, show p.d 0 - p.a 0 = p.outInit from he 0]
        exact ⟨h i (.adjoint false 0 b), h i (.adjoint true 0 b)⟩
    | middle v i j =>
      first
      | exact ⟨h j (.feature false v.castSucc b), h j (.feature true v.castSucc b)⟩
      | simp only [jacobianFactor, if_true, Edge.layer, he]
        exact ⟨h i (.adjoint false v.succ b), h i (.adjoint true v.succ b)⟩
    | output i =>
      first
      | exact ⟨h i (.feature false (Fin.last H) b), h i (.feature true (Fin.last H) b)⟩
      | simp only [jacobianFactor, if_true, Edge.layer, hread, Real.rpow_zero, one_mul, abs_one,
          and_self]
        linarith
  · intro b e
    have hd (v : Fin (H+1)) (i : Fin n) (g : ℝ) (hg' : g ≤ p.r) :
        (n : ℝ)^g * |E.feature true v W i b - E.feature true v W₀ i b| ≤ M := by
      have hpow := Real.rpow_le_rpow_of_exponent_le (by exact_mod_cast hn : 1 ≤ (n : ℝ)) hg'
      refine (mul_le_mul_of_nonneg_right hpow (abs_nonneg _)).trans ?_
      simpa only [passValue,abs_mul,abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)] using h i (.forwardChange v b)
    cases e with
    | input i j => simpa [jacobianFactor] using hM₀
    | middle v i j => exact hd v.castSucc j _ (by
        rw [freezeLoss, if_neg (show (Edge.middle v i j).layer ≠ _ from Fin.castSucc_ne_last v.succ)]
        exact min_le_left _ _)
    | output i => exact hd (Fin.last H) i _ (by simp [Edge.layer,freezeLoss])
  · intro i
    exact h i .readout
  · intro j hj b i
    exact h i (.gate ⟨H-j,Nat.lt_succ_of_le (Nat.sub_le H j)⟩ b)
  · intro j hj b i
    let v : Fin (H+1) := ⟨H-j,Nat.lt_succ_of_le (Nat.sub_le H j)⟩
    let x := preact E.φ E.data W v.val b i
    let y := preact E.φ E.data W₀ v.val b i
    let g := |L| * (1+|x|+|y|)^q
    have hv : H-v.val = j := by dsimp only [v]; omega
    have hg₀ : 0 ≤ g := mul_nonneg (abs_nonneg _) (pow_nonneg (by positivity) _)
    have hgate : |deriv E.φ x - deriv E.φ y| ≤ g*|x-y| := by
      have heq : (fun _ : Fin 1 => x) - (fun _ : Fin 1 => y) = fun _ => x-y := rfl
      simpa [heq,g,Pi.norm_def,Real.norm_eq_abs] using hL.abs (fun _ : Fin 1 => x) (fun _ => y)
    let a := (n : ℝ)^(hiddenFreeze p)
    let u := (n : ℝ)^p.outInit * upstream E.φ E.data W₀ j b i
    change |a*u*(deriv E.φ x-deriv E.φ y)| ≤ M
    calc
      _ ≤ |a*u| * (g*|x-y|) := by
        rw [abs_mul]
        exact mul_le_mul_of_nonneg_left hgate (abs_nonneg _)
      _ = |g*(a*(x-y))*u| := by simp only [abs_mul, abs_of_nonneg hg₀]; ring
      _ ≤ M := by simpa only [passValue,hv,g,a,u,x,y] using h i (.gateChange v b)
  · exact hop
  · intro j hj b i
    let v : Fin H := ⟨H-1-j,by omega⟩
    have hv : v.succ.val = H-j := by dsimp [v]; omega
    have hb' : H-(H-j) = j := by omega
    simpa only [passValue,sensitivity,hv,hb',passGate,mul_assoc] using h i (.transposeUpdate v b)

/-- A mixed weight tensor with stored changes has a register for each local source. -/
private theorem register_pass_value (hi : p.InitStable) (hb : p.TrainBounds)
    {ok : TrainingDraw H d B → Prop} {W : DrawWeights H d B} (hW : StoredChanges p ok W)
    (L : ℝ) (q : ℕ) (site : PassSite H d B) :
    Register ok (fun w i _ => E.passValue p L q (W w) (initial p w.z) i site) := by
  let V : DrawWeights H d B := fun w => initial p w.z
  have hV : StoredChanges p ok V := fun u => (Register.const 0).congr
    (fun w _ i j => by simp only [changeField,V,sub_self,mul_zero])
  let A (old : Bool) : DrawWeights H d B := if old then V else W
  have hA (old) : StoredChanges p ok (A old) := by cases old <;> first | exact hW | exact hV
  have pre (old : Bool) (v : Fin (H+1)) (b : Fin B) :
      Register ok (fun w i _ => preact E.φ E.data (A old w) v.val b i) :=
    (E.forward_registers p hi hb (hA old) b v.val (Nat.le_of_lt_succ v.isLt)).2
  have up (old : Bool) (v : Fin (H+1)) (b : Fin B) :=
    E.upstream_register p hi hb (hA old) b (H-v.val) (Nat.sub_le _ _)
  have sens (old : Bool) (v : Fin (H+1)) (b : Fin B) :
      Register ok (fun w i _ => (w.n : ℝ)^p.outInit * sensitivity E.φ E.data (A old w) v.val b i) := by
    simpa only [sensitivity,mul_assoc] using
      (up old v b).mul (Register.unary E.activation.derivative (pre old v b))
  have hrad (v : Fin (H+1)) : p.r ≤ p.radius v.castSucc :=
    Finset.inf'_le (fun j : Fin (H+1) => p.radius j.castSucc) (Finset.mem_univ v)
  have hθ : hiddenFreeze p ≤ p.r := min_le_left _ _
  have cut (v : Fin (H+1)) (b : Fin B) (r : ℝ) (hr : r ≤ p.r) (post : Bool) :=
    E.increment_register p hi hb hW b r v.val (Nat.le_of_lt_succ v.isLt)
      (fun j _ => hr.trans (hrad j)) post
  cases site with
  | data b j => exact Register.const _
  | feature old v b =>
    cases old with
    | false => exact Register.unary E.activation.pl (pre false v b)
    | true => exact Register.unary E.activation.pl (pre true v b)
  | forwardChange v b => exact cut v b p.r le_rfl true
  | adjoint old v b =>
    cases old with
    | false => exact sens false v b
    | true => exact sens true v b
  | gate v b => exact Register.unary E.activation.derivative (pre false v b)
  | readout =>
    let o := Fin.last (H+1)
    have hc : hiddenFreeze p + p.b o - p.c o ≤ 0 := by
      have ht : hiddenFreeze p ≤ p.c o - p.b o := min_le_right _ _
      linarith
    apply ((Register.power hc).mul (hW MuEdge.output)).congr
    intro w _ i _
    have hn : (0 : ℝ) < w.n := Nat.cast_pos.mpr w.pos
    have hscale : (w.n : ℝ)^(hiddenFreeze p + p.b o - p.c o) * (w.n : ℝ)^(p.a o+p.c o) =
        (w.n : ℝ)^(hiddenFreeze p) * (w.n : ℝ)^p.outInit := by
      rw [← Real.rpow_add hn, ← Real.rpow_add hn]
      congr 1
      dsimp only [AbcdParam.outInit,o]
      ring
    change (w.n : ℝ)^(hiddenFreeze p + p.b o - p.c o) * ((w.n : ℝ)^(p.a o+p.c o)*_) =
      (w.n : ℝ)^(hiddenFreeze p) * ((w.n : ℝ)^p.outInit*_)
    rw [← mul_assoc,hscale,mul_assoc]
    rfl
  | gateChange v b =>
    have ab {f : TrainingField H d B} (hf : Register ok f) : Register ok (fun w i j => |f w i j|) := by
      apply Register.unary (f := fun x : ℝ => |x|) _ hf
      obtain ⟨C,k,h⟩ := Blocks.PLx.coord (0 : Fin 1)
      exact ⟨C,k,fun u v => (abs_abs_sub_abs_le_abs_sub _ _).trans (h u v)⟩
    let base : TrainingField H d B := fun w i _ => 1 +
      |preact E.φ E.data (W w) v.val b i| + |preact E.φ E.data (V w) v.val b i|
    have hbase : Register ok base :=
      ((Register.const 1).add (ab (pre false v b))).add (ab (pre true v b))
    have hp (j : ℕ) : Register ok (fun w i l => base w i l^j) := by
      induction j with
      | zero => simpa only [pow_zero] using (Register.const (ok := ok) 1)
      | succ j ih => simpa only [pow_succ] using ih.mul hbase
    exact ((((Register.const |L|).mul (hp q)).mul (cut v b (hiddenFreeze p) hθ false)).mul (up true v b))
  | transposeUpdate v b =>
    exact change_action p hW v true (sens false v.succ b) (hiddenFreeze p) (hθ.trans (hrad v.succ))

/-- Restricting the batch to one column commutes with both finite passes. -/
private theorem pass_reindex {b c n : ℕ} (φ : ℝ → ℝ) (ξ : Fin b → Rows d)
    (π : Fin c → Fin b) (W : Weights H d n) :
    (∀ k a, preact φ (ξ ∘ π) W k a = preact φ ξ W k (π a)) ∧
    (∀ k a, upstream φ (ξ ∘ π) W k a = upstream φ ξ W k (π a)) := by
  have hp (k : ℕ) : ∀ a, preact φ (ξ ∘ π) W k a = preact φ ξ W k (π a) := by
    induction k with
    | zero => intro a; rfl
    | succ k ih => intro a; simp only [preact,ih]
  refine ⟨hp,?_⟩
  intro k
  induction k with
  | zero => intro a; rfl
  | succ k ih => intro a; simp only [upstream,hp,ih]

def PassSite.map {c : ℕ} (f : Fin B → Fin c) : PassSite H d B → PassSite H d c
  | .data b j => .data (f b) j
  | .feature old v b => .feature old v (f b)
  | .forwardChange v b => .forwardChange v (f b)
  | .adjoint old v b => .adjoint old v (f b)
  | .readout => .readout
  | .gate v b => .gate v (f b)
  | .gateChange v b => .gateChange v (f b)
  | .transposeUpdate v b => .transposeUpdate v (f b)

/-- A prescribed pass uses only the signals through its final update. -/
private theorem prescribed_passes_congr (η : ℝ) {χ ψ : ℕ → Rows B} {s : ℕ}
    (hχ : ∀ j ≤ s, χ j = ψ j) (l : Layer H) {n : ℕ} (z : Draw H d n) (t : ℝ) :
    E.prescribedPasses p (prescribed η χ) s l z t = E.prescribedPasses p (prescribed η ψ) s l z t := by
  have hh (v : ℕ) (hv : v ≤ s+1) :
      history p E.φ E.data (E.routine (prescribed η χ)) 0 (plain H d) z v =
      history p E.φ E.data (E.routine (prescribed η ψ)) 0 (plain H d) z v := by
    induction v with
    | zero => rfl
    | succ v ih =>
      have he := ih (Nat.le_of_succ_le hv)
      have hu (j : Fin (v+1)) : χ j.val = ψ j.val := hχ _ (by have := j.isLt; omega)
      have hraw : rawUpdate (n := n) p E.φ E.data (E.routine (prescribed η χ)) v =
          rawUpdate p E.φ E.data (E.routine (prescribed η ψ)) v := by
        funext past e
        simp only [rawUpdate,optimizerInput,prescribed,routine,hu]
      simp only [history,he,hraw]
      rfl
  simp only [prescribedPasses,weights,trained,hh s (Nat.le_succ s),hh (s+1) le_rfl]

/-- Linear interpolation between successive stored updates also has stored changes. -/
private theorem stored_pass_segment {ok : TrainingDraw H d B → Prop} {W U : DrawWeights H d B}
    (hW : StoredChanges p ok W) (hU : StoredChanges p ok U) (l : Layer H) :
    StoredChanges p ok (fun w => segmentWeights (W w) (U w) l w.η) := by
  intro m
  let field (k : ℕ) : TrainingField H d B := changeField p (fun w => updatePrefix (W w) (U w) k) m
  have hfield (k : ℕ) : Register ok (field k) := by
    have hl (w : TrainingDraw H d B) (i j : Fin w.n) :
        (MuEdge.atRow m i j).layer = MuEdge.layer m := by cases m <;> rfl
    by_cases hm : (MuEdge.layer m).val < k
    · exact (hU m).congr fun w _ i j => by simp only [field,changeField,updatePrefix,hl,if_pos hm]
    · exact (hW m).congr fun w _ i j => by simp only [field,changeField,updatePrefix,hl,if_neg hm]
  apply ((hfield l.val).add ((Register.scalar .rate).mul ((hfield (l.val+1)).sub (hfield l.val)))).congr
  intro w _ i j
  simp only [field,changeField,segmentWeights,TrainingScalar.value]
  ring

set_option maxHeartbeats 1000000 in
/-- Replay the prescribed history with a scalar slot for each signal and one for the segment parameter. -/
private theorem prescribed_pass_program (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (η : ℝ) (s : ℕ) (l : Layer H) :
    ∃ (J K : ℕ) (P : PrimitiveProgram H (d+1) J), ∀ n : ℕ, 0 < n → ∀ (z : Draw H d n) R,
      1 ≤ R → ∀ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ R) → ∀ t ∈ Set.Ioo (0 : ℝ) 1,
        ∃ c : Rows J, ‖c‖ ≤ R ∧ ∀ M, 2 ≤ M →
          (∀ m : Fin H, Programs.Stab.OpNormLe (fun i j => initial p z (.middle m j i)) M) →
          (∀ i, ‖P.rows K c z i‖ ≤ M) → ∀ u,
            E.PassSources p (E.prescribedPasses p (prescribed η χ) s l z t u) (initial p z) M := by
  classical
  let J := Fintype.card (Fin (s+1) × Fin B)
  let addr := Fintype.equivFin (Fin (s+1) × Fin B)
  let π (a : Fin J) := (addr.symm a).2
  let rep (a : Fin B) := addr (0,a)
  have hπ (a : Fin B) : π (rep a) = a := by simp [π,rep]
  let E' : Experiment H d J :=
    ⟨E.φ, E.data ∘ π, E.Q, E.activation, E.optimizer, by
      obtain ⟨a,j,h⟩ := E.nonzero
      exact ⟨rep a,j,by simpa only [Function.comp_apply,hπ] using h⟩⟩
  have pre {n : ℕ} (W : Weights H d n) (j : ℕ) (b : Fin B) :
      preact E'.φ E'.data W j (rep b) = preact E.φ E.data W j b := by
    simpa only [E',hπ] using (pass_reindex E.φ E.data π W).1 j (rep b)
  have rev {n : ℕ} (W : Weights H d n) (j : ℕ) (b : Fin B) :
      upstream E'.φ E'.data W j (rep b) = upstream E.φ E.data W j b := by
    simpa only [E',hπ] using (pass_reindex E.φ E.data π W).2 j (rep b)
  let ok := fun _ : TrainingDraw H d J => True
  let signal (w : TrainingDraw H d J) (j : ℕ) (b : Fin B) :=
    if hj : j ≤ s then w.b (addr (⟨j,Nat.lt_succ_of_le hj⟩,b)) else 0
  let W (v : ℕ) : DrawWeights H d J := fun w => E.weights p (prescribed η (signal w)) v w.z
  have grad (v : ℕ) (hv : v ≤ s) (hW : StoredChanges p ok (W v)) (m : MuEdge H d) :
      Register ok (fun w i j => optimizerInput p E.φ E.data (E.routine (prescribed η (signal w)))
        v (W v w) (MuEdge.atRow m i j)) := by
    have hsignal (b : Fin B) : Register ok (fun w _ _ => signal w v b) := by
      simpa only [signal,dif_pos hv,TrainingScalar.value] using
        (Register.scalar (ok := ok) (.baseline (addr (⟨v,Nat.lt_succ_of_le hv⟩,b))))
    have hpre (a : Fin (H+1)) (b : Fin B) :
        Register ok (fun w i _ => preact E.φ E.data (W v w) a.val b i) :=
      (E'.forward_registers p hi hb hW (rep b) a.val (Nat.le_of_lt_succ a.isLt)).2.congr
        fun w _ i _ => congrFun (pre _ _ _) i
    have hsens (a : Fin (H+1)) (b : Fin B) :
        Register ok (fun w i _ => (w.n : ℝ)^p.outInit * sensitivity E.φ E.data (W v w) a.val b i) := by
      have hu := E'.upstream_register p hi hb hW (rep b) (H-a.val) (Nat.sub_le _ _)
      apply (hu.mul (Register.unary E.activation.derivative (hpre a b))).congr
      intro w _ i _
      rw [rev]
      simp only [sensitivity,mul_assoc]
    have hx (a : Fin (H+1)) (b : Fin B) := Register.unary E.activation.pl (hpre a b)
    have he (a : Fin (H+1)) : p.d a.castSucc-p.a a.castSucc = p.outInit := by rw [hg.1]; ring
    cases m with
    | input j =>
      apply (Register.sum fun b => (hsignal b).mul ((hsens 0 b).mul (Register.const (E.data b j)))).congr
      intro w _ i _
      simp only [optimizerInput,routine,prescribed,MuEdge.atRow,Edge.layer,jacobian,
        show p.d 0-p.a 0 = p.outInit from he 0,Fin.val_zero,Finset.mul_sum]
      exact Finset.sum_congr rfl fun b _ => by ring
    | middle m =>
      apply (Register.sum fun b => (hsignal b).mul ((hsens m.succ b).mul (hx m.castSucc b).column)).congr
      intro w _ i j
      simp only [optimizerInput,routine,prescribed,MuEdge.atRow,Edge.layer,jacobian,he,
        Fin.val_succ,Fin.val_castSucc,Finset.mul_sum]
      exact Finset.sum_congr rfl fun b _ => by ring
    | output =>
      apply (Register.sum fun b => (hsignal b).mul (hx (Fin.last H) b)).congr
      intro w _ i _
      simp only [optimizerInput,routine,prescribed,MuEdge.atRow,Edge.layer,jacobian,hg.2,
        sub_self,Real.rpow_zero,one_mul,Fin.val_last]
  have stored (v : ℕ) : v ≤ s+1 → StoredChanges p ok (W v) := by
    induction v using Nat.strong_induction_on with
    | h v ih =>
      intro hv m
      cases v with
      | zero =>
        exact (Register.const 0).congr fun w _ i j => by
          simp only [changeField,W,weights,trained,history,sub_self,mul_zero]
      | succ v =>
        have hvs : v ≤ s := by omega
        have hu := Register.map _ (E.optimizer.regular (MuEdge.layer m) v)
          (fun b : Fin (v+1) => grad b.val (by have := b.isLt; omega) (ih b.val b.isLt (by have := b.isLt; omega)) m)
        apply ((ih v (Nat.lt_succ_self v) (by omega) m).sub ((Register.const η).mul hu)).congr
        intro w _ i j
        let e := MuEdge.atRow m i j
        let a := MuEdge.layer m
        let T := prescribed η (signal w)
        have he : e.layer = a := by cases m <;> rfl
        let g := E.Q a v fun b => optimizerInput p E.φ E.data (E.routine T) b.val (W b.val w) e
        have step : W (v+1) w e = W v w e - η*(w.n : ℝ)^(-(p.a a+p.c a))*g := by
          change history p E.φ E.data (E.routine T) 0 (plain H d) w.z (v+1) (Fin.last (v+1)) e = _
          simp only [history,Fin.snoc_last,sub_zero,one_mul,plain,div_one,rawUpdate,he,
            E.history_entry p T w.z v]
          rfl
        have hcancel : (w.n : ℝ)^(p.a a+p.c a) * (w.n : ℝ)^(-(p.a a+p.c a)) = 1 := by
          rw [← Real.rpow_add (Nat.cast_pos.mpr w.pos),add_neg_cancel,Real.rpow_zero]
        change (w.n : ℝ)^(p.a a+p.c a)*(W v w e-initial p w.z e) - η*g =
          (w.n : ℝ)^(p.a a+p.c a)*(W (v+1) w e-initial p w.z e)
        rw [step]
        linear_combination η*g*hcancel
  let U (u : Fin ((s+1)+1)) : DrawWeights H d J :=
    fun w => E.prescribedPasses p (prescribed η (signal w)) s l w.z w.η u
  have hU (u) : StoredChanges p ok (U u) := by
    refine Fin.cases ?_ (fun b => ?_) u
    · exact stored_pass_segment p (stored s (Nat.le_succ s)) (stored (s+1) le_rfl) l
    · intro m
      apply (stored b.val (by have := b.isLt; omega) m).congr
      intro w _ i j
      simp only [U,prescribedPasses,Fin.cons_succ,changeField,W,E.history_entry]
  obtain ⟨L,q,hL⟩ := E.activation.derivative
  let I := Fin ((s+1)+1) × PassSite H d B
  let field (j : I) : TrainingField H d J := fun w i _ => E.passValue p L q (U j.1 w) (initial p w.z) i j.2
  have hf (j : I) : Register ok (field j) := by
    apply (E'.register_pass_value p hi hb (hU j.1) L q (j.2.map rep)).congr
    intro w _ i _
    rcases j with ⟨u,j⟩
    cases j <;> simp only [field,PassSite.map,passValue,feature,if_true,sensitivity,pre,rev] <;>
      simp only [E',Function.comp_apply,hπ]
  obtain ⟨slots,hslots⟩ := Register.family hf
  obtain ⟨f,hf',hrepr⟩ := hslots slots (fun _ h => h)
  obtain ⟨P,K,idx,_,hP⟩ := compile_row_exprs f hf' (fun _ _ => 0)
    (fun _ _ _ _ => Blocks.PLx.const _)
  refine ⟨_,K,P,?_⟩
  intro n hn z R hR χ hχ t ht
  let w : TrainingDraw H d J := ⟨n,hn,z,t,fun b => χ (addr.symm b).1.val (addr.symm b).2⟩
  have herr (j : ℕ) (hj : j ≤ s) : signal w j = χ j := by
    funext b
    simp only [signal,dif_pos hj,w,Equiv.symm_apply_apply]
  have hw := E.prescribed_passes_congr p η herr l z t
  refine ⟨MuSample.c (w.sample slots),?_,?_⟩
  · apply (pi_norm_le_iff_of_nonneg (zero_le_one.trans hR)).2
    intro a
    change |((Fintype.equivFin slots).symm a).val.value t n w.b| ≤ R
    cases ((Fintype.equivFin slots).symm a).val with
    | baseline j =>
      exact (norm_le_pi_norm _ _).trans (hχ (addr.symm j).1.val (Nat.le_of_lt_succ (addr.symm j).1.isLt))
    | rate => exact (abs_of_pos ht.1).le.trans (ht.2.le.trans hR)
    | power a ha =>
      rw [TrainingScalar.value,abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)]
      exact (Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hn) (neg_nonpos.mpr ha)).trans hR
  · intro M hM hop hbnd u
    apply E.pass_sources_of_values p hn hg hL _ _ hM hop
    intro i j
    have hr := (hP (w.sample slots) i).1 (u,j)
    rw [hrepr w trivial i i (u,j)] at hr
    change P.rows K (MuSample.c (w.sample slots)) z i (idx (u,j)) =
      E.passValue p L q (E.prescribedPasses p (prescribed η (signal w)) s l z t u) (initial p z) i j at hr
    rw [hw] at hr
    rw [← hr]
    exact (norm_le_pi_norm _ _).trans (hbnd i)

/-- The remaining Gaussian estimate concerns single-neuron forward and reverse factors. -/
private theorem prescribed_pass_row_moment (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (η : ℝ) (s : ℕ) (l : Layer H) (k : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ V : Draw H d n → ℝ, Integrable (fun z => V z ^ k) (primitiveLaw H (d+1) n) ∧
        (∫ z, V z ^ k ∂primitiveLaw H (d+1) n) ≤ (n : ℝ) * (C * (1+2*R)^q) ∧
        ∀ z, max R (B : ℝ) ≤ V z ∧ ∀ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ R) →
          ∀ t ∈ Set.Ioo (0 : ℝ) 1, ∃ D : Rows n, (∀ i, 1 ≤ D i) ∧
            (∑ i, D i^2) ≤ (n : ℝ) * V z^2 ∧
            ∀ (u : Fin ((s+1)+1)) (b : Fin B) (back : Bool) (e : Edge H d n),
              let W := E.prescribedPasses p (prescribed η χ) s l z t u
              let x := E.jacobianFactor p W b back e
              let y := E.jacobianFactor p (initial p z) b back e
              |x| ≤ V z ∧ |y| ≤ V z ∧
                (n : ℝ)^(freezeLoss p e.layer) * |x-y| ≤ edgeRowMax D e := by
  classical
  let a := 4*H+3
  let N := (Fintype.card (Fin ((s+1)+1) × Fin B × Fin (H+1)) : ℝ) + 1
  have hN : 1 ≤ N := le_add_of_nonneg_left (Nat.cast_nonneg _)
  obtain ⟨J,K,P,htape⟩ := E.prescribed_pass_program p hi hg hb η s l
  obtain ⟨C,q,hC,hprog⟩ := pass_program_envelope (B := B) p P K (a*k) hi
  have hNk := pow_nonneg (zero_le_one.trans hN) k
  refine ⟨N^k*C, q, mul_nonneg hNk hC, ?_⟩
  intro n hn R hR
  obtain ⟨M,hMi,hME,hM⟩ := hprog n hn R hR
  let V := fun z => N*M z^a
  have hp (z) : V z^k = N^k*M z^(a*k) := by simp only [V,mul_pow,pow_mul]
  refine ⟨V, ?_, ?_, ?_⟩
  · simpa only [hp] using hMi.const_mul (N^k)
  · simp_rw [hp]
    rw [integral_const_mul]
    exact (mul_le_mul_of_nonneg_left hME hNk).trans_eq (by ring)
  · intro z
    obtain ⟨hm,hbox,hop,hrow⟩ := hM z
    have hm₁ : 1 ≤ M z := by linarith
    have hMV : M z ≤ V z := calc
      _ ≤ M z^a := by
        simpa only [pow_one] using pow_le_pow_right₀ hm₁ (show 1 ≤ a by dsimp [a]; omega)
      _ ≤ _ := le_mul_of_one_le_left (pow_nonneg (zero_le_one.trans hm₁) _) hN
    refine ⟨hbox.trans hMV, ?_⟩
    intro χ hχ t ht
    obtain ⟨c,hc,hpass⟩ := htape n hn z R hR χ hχ t ht
    have hs := hpass (M z) hm hop (hrow c hc)
    obtain ⟨D,hD,he,hgap⟩ := E.pass_error_rows p
      (E.prescribedPasses p (prescribed η χ) s l z t) (initial p z) hm hg hs
    refine ⟨D,hD,he,?_⟩
    intro u b back e
    have h := (hs u).ordinary b back e
    exact ⟨h.1.trans hMV, h.2.trans hMV, hgap u b back e⟩

/-- A common scalar envelope survives the finite signal contraction and the head projection. -/
private def packJacobians {s : ℕ} (a : Fin B) (χ : Fin (s+1) → Rows B) :
    (Fin ((s+1)+1) → Rows B) →ₗ[ℝ] Rows ((s+1)+1) where
  toFun x := Fin.cons (x 0 a) (fun u => ∑ b, χ u b * x u.succ b)
  map_add' x y := by
    funext j
    refine Fin.cases ?_ (fun u => ?_) j
    · rfl
    · simp only [Pi.add_apply, Fin.cons_succ, mul_add, Finset.sum_add_distrib]
  map_smul' c x := by
    funext j
    refine Fin.cases ?_ (fun u => ?_) j
    · rfl
    · simp only [Pi.smul_apply, Fin.cons_succ, RingHom.id_apply, smul_eq_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring

/-- The packing norm costs at most one factor each for batch size and signal amplitude. -/
private theorem packJacobians_bound {s : ℕ} (a : Fin B) (χ : Fin (s+1) → Rows B)
    {M A : ℝ} (hM : 1 ≤ M) (hB : (B : ℝ) ≤ M) (hχ : ∀ u b, |χ u b| ≤ M)
    (hA : 0 ≤ A) (x : Fin ((s+1)+1) → Rows B) (hx : ∀ u b, |x u b| ≤ A) :
    ‖packJacobians a χ x‖ ≤ M^2 * A := by
  apply (pi_norm_le_iff_of_nonneg (mul_nonneg (sq_nonneg _) hA)).2
  refine Fin.cases ?_ (fun u => ?_)
  · change ‖x 0 a‖ ≤ _
    rw [Real.norm_eq_abs]
    exact (hx 0 a).trans (le_mul_of_one_le_left hA (one_le_pow₀ hM))
  · change ‖∑ b, χ u b * x u.succ b‖ ≤ _
    calc
      _ ≤ ∑ b, ‖χ u b * x u.succ b‖ := norm_sum_le _ _
      _ ≤ ∑ _ : Fin B, M * A := Finset.sum_le_sum fun b _ => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul (hχ u b) (hx u.succ b) (abs_nonneg _) (zero_le_one.trans hM)
      _ = (B : ℝ) * (M * A) := by simp [nsmul_eq_mul]
      _ ≤ M * (M * A) := mul_le_mul_of_nonneg_right hB (mul_nonneg (zero_le_one.trans hM) hA)
      _ = _ := by ring

/-- A common moment envelope for the Jacobian histories and their scaled mean-square difference. -/
private theorem prescribed_jacobian_box_energy (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    (m r : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ U : Draw H d n → ℝ, Integrable (fun z => U z ^ r) (primitiveLaw H (d+1) n) ∧
        (∫ z, U z ^ r ∂primitiveLaw H (d+1) n) ≤ (n : ℝ) * (C * (1 + 2*R)^q) ∧
        ∀ (z : Draw H d n) (χ : ℕ → Rows B), (∀ j ≤ s, ‖χ j‖ ≤ R) →
          ∀ t ∈ Set.Ioo (0 : ℝ) 1,
            let X := E.mixedSlopeSamples p (prescribed S.η χ) s a l z t
            let Y := baseSamples E.φ E.data s a (fun j => χ j.val) z
            edgeAverage l (fun e => (1 + ‖X e‖ + ‖Y e‖)^m +
              ((n : ℝ)^(freezeLoss p l) * ‖X e - Y e‖)^2) ≤ U z := by
  let K := 4*m+6
  let c : ℝ := (3^m+4) * ((d : ℝ)+2)
  have hc : 0 ≤ c := by
    dsimp [c]
    positivity
  obtain ⟨C,q,hC,hbox⟩ := E.prescribed_pass_row_moment p hi hg hb hr S.η s l ((K+2)*r)
  refine ⟨c^r*C, q, mul_nonneg (pow_nonneg hc _) hC, ?_⟩
  intro n hn R hR
  obtain ⟨V,hint,hI,hV⟩ := hbox n hn R hR
  have hpow (z : Draw H d n) : (c * V z^(K+2))^r = c^r * V z^((K+2)*r) := by
    rw [mul_pow, ← pow_mul]
  refine ⟨fun z => c * V z^(K+2), ?_, ?_, ?_⟩
  · simp_rw [hpow]
    exact hint.const_mul _
  · calc
      _ = c^r * (∫ z, V z^((K+2)*r) ∂primitiveLaw H (d+1) n) := by
        simp_rw [hpow]
        exact integral_const_mul _ _
      _ ≤ c^r * ((n : ℝ) * (C * (1+2*R)^q)) := mul_le_mul_of_nonneg_left hI (pow_nonneg hc _)
      _ = _ := by ring
  intro z χ hχ t ht
  let M := V z
  have hRM : R ≤ M := (le_max_left _ _).trans (hV z).1
  have hBM : (B : ℝ) ≤ M := (le_max_right _ _).trans (hV z).1
  have hM := hR.trans hRM
  have hM₀ := zero_le_one.trans hM
  obtain ⟨D,hD,hmean,hrows⟩ := (hV z).2 χ hχ t ht
  let G : Weights H d n := edgeRowMax D
  have hG (e : Edge H d n) : 1 ≤ G e := by
    cases e with
    | input i j => exact hD i
    | middle k i j => exact (hD i).trans (le_max_left _ _)
    | output i => exact hD i
  let T := prescribed S.η χ
  let W := E.prescribedPasses p T s l z t
  let P := AbcdParam.ntp (H+1)
  have hP : P.UniformConditions (1/2) := uniform_self (H := H) (1/2) (by norm_num) le_rfl
  let X := E.mixedSlopeSamples p T s a l z t
  let Y := baseSamples E.φ E.data s a (fun u => χ u.val) z
  let x (e : Edge H d n) (u : Fin ((s+1)+1)) (b : Fin B) :=
    (n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data (W u) b e
  let y (e : Edge H d n) (_ : Fin ((s+1)+1)) (b : Fin B) :=
    (n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data (initial p z) b e
  let L := packJacobians a (fun u : Fin (s+1) => χ u.val)
  have hX (e : Edge H d n) : X e = L (x e) := by
    funext j
    refine Fin.cases ?_ (fun u => ?_) j
    · rfl
    · change (n : ℝ)^(p.d e.layer - p.a e.layer) *
          (∑ b, χ u.val b * jacobian E.φ E.data (W u.succ) b e) =
          ∑ b, χ u.val b * ((n : ℝ)^(p.d e.layer - p.a e.layer) * jacobian E.φ E.data (W u.succ) b e)
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
  have hY (e : Edge H d n) : Y e = L (y e) := by
    have hbase (i : Fin 1) (u : Fin ((s+1)+1)) (b : Fin B) :
        NT.baseTangent (T := 0) E.φ E.data 1 z e (i,b) = y e u b := by
      simpa only [NT.baseTangent, one_pow, one_mul, y, P] using
        (E.probe_hidden_jacobian p hi hg hP.1 hP.2.1 hn z b e).symm
    funext j
    refine Fin.cases (hbase 0 0 a) (fun u => ?_) j
    change (∑ b, χ u.val b * NT.baseTangent (T := 0) E.φ E.data 1 z e (NT.timeIndex 0 u.val, b)) =
      ∑ b, χ u.val b * y e u.succ b
    exact Finset.sum_congr rfl fun b _ =>
      congrArg (χ u.val b * ·) (hbase (NT.timeIndex 0 u.val) u.succ b)
  let w (e : Edge H d n) := (n : ℝ)^(freezeLoss p e.layer)
  have hw (e : Edge H d n) : 0 ≤ w e := Real.rpow_nonneg (Nat.cast_nonneg _) _
  have hpair (e : Edge H d n) (u : Fin ((s+1)+1)) (b : Fin B) :
      |x e u b| ≤ M^2 ∧ |y e u b| ≤ M^2 ∧ w e * |x e u b - y e u b| ≤ 2*M*G e := by
    let A := fun h => E.jacobianFactor p (W u) b h e
    let F := fun h => E.jacobianFactor p (initial p z) b h e
    have h (back : Bool) : |A back| ≤ M ∧ |F back| ≤ M ∧
        w e * |A back - F back| ≤ G e := hrows u b back e
    have hx : x e u b = A true * A false := (E.jacobianFactor_mul p (W u) b e).symm
    have hy : y e u b = F true * F false := (E.jacobianFactor_mul p (initial p z) b e).symm
    simp only [hx, hy, abs_mul, pow_two]
    refine ⟨mul_le_mul (h true).1 (h false).1 (abs_nonneg _) hM₀,
      mul_le_mul (h true).2.1 (h false).2.1 (abs_nonneg _) hM₀, ?_⟩
    rw [show A true*A false - F true*F false =
      (A true-F true)*A false + F true*(A false-F false) by ring]
    calc
      _ ≤ w e * (|(A true-F true)*A false| + |F true*(A false-F false)|) :=
        mul_le_mul_of_nonneg_left (abs_add_le _ _) (hw e)
      _ = (w e * |A true-F true|) * |A false| + |F true| * (w e * |A false-F false|) := by
        simp only [abs_mul]
        ring
      _ ≤ G e*M + M*G e := add_le_add
        (mul_le_mul (h true).2.2 (h false).1 (abs_nonneg _) (zero_le_one.trans (hG e)))
        (mul_le_mul (h true).2.1 (h false).2.2 (mul_nonneg (hw e) (abs_nonneg _)) hM₀)
      _ = _ := by ring
  have hsig (u : Fin (s+1)) (b : Fin B) : |χ u.val b| ≤ M := by
    simpa only [Real.norm_eq_abs] using
      (norm_le_pi_norm (χ u.val) b).trans ((hχ u.val (Nat.le_of_lt_succ u.isLt)).trans hRM)
  let A : ℝ := (3^m+4) * M^K
  have hA : 0 ≤ A := mul_nonneg (by positivity) (pow_nonneg hM₀ K)
  have hpoint (e : Edge H d n) :
      (1 + ‖X e‖ + ‖Y e‖)^m + (w e * ‖X e - Y e‖)^2 ≤ A * G e^2 := by
    have pack {Z : Fin ((s+1)+1) → Rows B} {a₀ : ℝ} (ha₀ : 0 ≤ a₀)
        (hZ : ∀ u b, |Z u b| ≤ a₀) : ‖L Z‖ ≤ M^2 * a₀ :=
      packJacobians_bound _ _ hM hBM hsig ha₀ Z hZ
    have hsize : 1 + ‖X e‖ + ‖Y e‖ ≤ 3*M^4 := by
      rw [hX, hY]
      nlinarith only [pack (sq_nonneg M) (fun u b => (hpair e u b).1),
        pack (sq_nonneg M) (fun u b => (hpair e u b).2.1), (one_le_pow₀ hM : 1 ≤ M^4)]
    have hdiff : w e * ‖X e - Y e‖ ≤ 2*M^3*G e := by
      have hz : 0 ≤ 2*M*G e := mul_nonneg (mul_nonneg (by norm_num) hM₀) (zero_le_one.trans (hG e))
      have hf := pack (Z := w e • (x e - y e)) hz (fun u b => by
        change |w e * (x e u b - y e u b)| ≤ _
        rw [abs_mul, abs_of_nonneg (hw e)]
        exact (hpair e u b).2.2)
      rw [map_smul, map_sub, ← hX, ← hY, norm_smul, Real.norm_eq_abs, abs_of_nonneg (hw e)] at hf
      calc
        _ ≤ M^2 * (2*M*G e) := hf
        _ = _ := by ring
    have hK₁ : M^(4*m) ≤ M^K := pow_le_pow_right₀ hM (Nat.le_add_right _ _)
    have hK₂ : M^6 ≤ M^K := pow_le_pow_right₀ hM (Nat.le_add_left _ _)
    have hlarge : (1+‖X e‖+‖Y e‖)^m ≤ 3^m * (M^K * G e^2) := calc
      _ ≤ (3*M^4)^m := pow_le_pow_left₀ (by positivity) hsize _
      _ = 3^m * M^(4*m) := by rw [mul_pow, pow_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_left (hK₁.trans
        (le_mul_of_one_le_right (pow_nonneg hM₀ _) (one_le_pow₀ (hG e)))) (by positivity)
    have hsmall : (w e * ‖X e - Y e‖)^2 ≤ 4 * (M^K * G e^2) := calc
      _ ≤ (2*M^3*G e)^2 := pow_le_pow_left₀ (mul_nonneg (hw e) (norm_nonneg _)) hdiff _
      _ = 4 * (M^6 * G e^2) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hK₂ (sq_nonneg _)) (by norm_num)
    calc
      _ ≤ _ := add_le_add hlarge hsmall
      _ = _ := by
        dsimp only [A]
        ring
  let g : Weights H d n := fun e => G e^2
  calc
    _ = edgeAverage l (fun e => (1+‖X e‖+‖Y e‖)^m + (w e * ‖X e - Y e‖)^2) := by
      change layerSum _ l / _ = layerSum _ l / _
      apply congrArg (fun v : ℝ => v / (n : ℝ)^(2*NT.countExponent l))
      apply layerSum_eq_on l
      intro e he
      simp only [w, he]
      rfl
    _ ≤ edgeAverage l (A • g) := edgeAverage_mono l hpoint
    _ = A * edgeAverage l g := map_smul (edgeAverage l) A g
    _ ≤ A * (((d : ℝ)+2) * M^2) := mul_le_mul_of_nonneg_left
      (edgeRowMax_energy hn l D (sq_nonneg M) hmean) hA
    _ = c * V z^(K+2) := by
      dsimp only [A,c,M]
      rw [pow_add (V z) K 2]
      ring

/-- Moment envelope for the normalized directional derivative and its frozen error on a finite signal box. -/
private theorem prescribed_slope_box_moment (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H)
    (k : ℕ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ n : ℕ, 0 < n → ∀ R : ℝ, 1 ≤ R →
      ∃ M : Draw H d n → ℝ,
        Integrable (fun z => M z ^ 4) (primitiveLaw H (d+1) n) ∧
        (∫ z, M z ^ 4 ∂primitiveLaw H (d+1) n) ≤ (n : ℝ) * (C * (1 + 2*R)^q) ∧
        ∀ (z : Draw H d n) (χ : ℕ → Rows B), (∀ j ≤ s, ‖χ j‖ ≤ R) →
          ∀ t ∈ Set.Ioo (0 : ℝ) 1,
            let w := logitPower p l
            let v := deriv (E.secantPath p (prescribed S.η χ) s a l z) t
            let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l z
            (max ((n : ℝ)^(-w) * |v|) ((n : ℝ)^(freezeLoss p l-w) *
              |v + S.η * (n : ℝ)^w * K|))^k ≤ M z := by
  let F (x : Rows ((s+1)+1)) := x 0 * E.Q l s (fun u => x u.succ)
  have hF : Blocks.PLx F := (Blocks.PLx.coord 0).mul
    (Blocks.PLx.comp_pl (E.optimizer.regular l s) (s := fun u x => x u.succ)
      fun u => Blocks.PLx.coord u.succ)
  obtain ⟨L,m,hL,htest⟩ := slope_test_energy F hF (by simp [F])
  obtain ⟨C,q,hC,hbox⟩ := E.prescribed_jacobian_box_energy p hi hg hb hr S s a l m (k*4)
  let D := |S.η| * L
  let c := D^(k*4)
  have hc : 0 ≤ c := pow_nonneg (mul_nonneg (abs_nonneg S.η) hL) _
  refine ⟨c*C, q, mul_nonneg hc hC, ?_⟩
  intro n hn R hR
  obtain ⟨U,hint,hI,hU⟩ := hbox n hn R hR
  have hpow (z : Draw H d n) : ((D * U z)^k)^4 = c * U z^(k*4) := by
    rw [← pow_mul, mul_pow]
  refine ⟨fun z => (D * U z)^k, ?_, ?_, ?_⟩
  · simp_rw [hpow]
    exact hint.const_mul c
  · calc
      _ = c * (∫ z, U z^(k*4) ∂primitiveLaw H (d+1) n) := by
        simp_rw [hpow]
        exact integral_const_mul _ _
      _ ≤ c * ((n : ℝ) * (C * (1 + 2*R)^q)) := mul_le_mul_of_nonneg_left hI hc
      _ = _ := by ring
  · intro z χ hχ t ht
    let T := prescribed S.η χ
    let X := E.mixedSlopeSamples p T s a l z t
    let Y := baseSamples E.φ E.data s a (fun j => χ j.val) z
    let A : Weights H d n →ₗ[ℝ] ℝ := edgeAverage l
    let x : Weights H d n := fun e => F (X e)
    let y : Weights H d n := fun e => F (Y e)
    let b := (n : ℝ)^(freezeLoss p l)
    let G : Weights H d n := fun e => (1 + ‖X e‖ + ‖Y e‖)^m + (b * ‖X e - Y e‖)^2
    have hb₀ : 0 ≤ b := Real.rpow_nonneg (Nat.cast_nonneg _) _
    have hG : A G ≤ U z := hU z χ hχ t ht
    have bound (f : Weights H d n) (hf : ∀ e, |f e| ≤ L * G e) : |A f| ≤ L * U z := calc
      |A f| ≤ A (L • G) := abs_edgeAverage_le l hf
      _ = L * A G := map_smul A L G
      _ ≤ _ := mul_le_mul_of_nonneg_left hG hL
    have hx : |A x| ≤ L * U z := bound x fun e => (htest (X e) (Y e) b hb₀).1
    have hxy : b * |A x - A y| ≤ L * U z := by
      have h := bound (b • (x-y)) fun e => by
        change |b * (F (X e) - F (Y e))| ≤ L * G e
        rw [abs_mul, abs_of_nonneg hb₀]
        exact (htest (X e) (Y e) b hb₀).2
      simpa only [map_smul, map_sub, smul_eq_mul, abs_mul, abs_of_nonneg hb₀] using h
    let w := logitPower p l
    have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hv : deriv (E.secantPath p T s a l z) t = (-S.η * (n : ℝ)^w) * A x :=
      E.secantPath_deriv_eq p hg T s a l hn z t
    have hpair : (-S.η * (n : ℝ)^w) * A x + S.η * (n : ℝ)^w * A y =
        (-S.η * (n : ℝ)^w) * (A x - A y) := by ring
    have scale (v Z : ℝ) : (n : ℝ)^v * |(-S.η * (n : ℝ)^w) * Z| =
        |S.η| * ((n : ℝ)^(v+w) * |Z|) := by
      rw [abs_mul, abs_mul, abs_neg, abs_of_nonneg (Real.rpow_nonneg hp.le _), Real.rpow_add hp]
      ring
    change (max ((n : ℝ)^(-w) * |deriv (E.secantPath p T s a l z) t|)
      ((n : ℝ)^(freezeLoss p l-w) * |deriv (E.secantPath p T s a l z) t +
        S.η * (n : ℝ)^w * A y|))^k ≤ (D * U z)^k
    rw [hv, hpair, scale, scale, neg_add_cancel, sub_add_cancel, Real.rpow_zero, one_mul]
    apply pow_le_pow_left₀ ((mul_nonneg (abs_nonneg _) (abs_nonneg _)).trans (le_max_left _ _))
    change max (|S.η| * |A x|) (|S.η| * (b * |A x - A y|)) ≤ (|S.η| * L) * U z
    rw [mul_assoc]
    exact max_le (mul_le_mul_of_nonneg_left hx (abs_nonneg _))
      (mul_le_mul_of_nonneg_left hxy (abs_nonneg _))

/-- A one-width tail for one normalized mixed-layer secant at a prescribed moment order. -/
private theorem prescribed_secant_moment_tail (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (s : ℕ) (a : Fin B) (l : Layer H) (k : ℕ) :
    ∃ e : ℝ, 0 < e ∧ Rate.SummableRate (fun n => primitiveLaw H (d+1) n
      {z | ∃ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ (n : ℝ)^e) ∧
        (n : ℝ) < (E.scaledSecantSize p S s a l χ z)^k}) := by
  obtain ⟨C,q,hC,hbox⟩ := E.prescribed_slope_box_moment p hi hg hb hr S s a l k
  let e : ℝ := 1 / ((q : ℝ) + 1)
  have he : 0 < e := by
    dsimp [e]
    positivity
  refine ⟨e, he, Rate.rateIdeal_summableRate.ofReal_inv_sq (fun _ => prob_le_one) (C := C * 3^q) ?_⟩
  intro n hn
  let μ := primitiveLaw H (d+1) n
  have hp : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
  let R := (n : ℝ)^e
  have hR : 1 ≤ R := Real.one_le_rpow h₁ he.le
  obtain ⟨M,hint,hI,hM⟩ := hbox n hn R hR
  have hRq : R^q ≤ n := by
    have hd : 0 < (q : ℝ) + 1 := by positivity
    have heq : e * (q : ℝ) ≤ 1 := by
      dsimp only [e]
      rw [one_div_mul_eq_div, div_le_one hd]
      linarith
    calc
      R^q = (n : ℝ)^(e * (q : ℝ)) := (Real.rpow_mul_natCast hp.le e q).symm
      _ ≤ (n : ℝ)^(1 : ℝ) := Real.rpow_le_rpow_of_exponent_le h₁ heq
      _ = _ := Real.rpow_one _
  have hpoly : C * (1 + 2*R)^q ≤ (C * 3^q) * n := by
    calc
      _ ≤ C * (3 * R)^q :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) (by linarith) q) hC
      _ = (C * 3^q) * R^q := by rw [mul_pow, mul_assoc]
      _ ≤ _ := mul_le_mul_of_nonneg_left hRq (by positivity)
  let bad := {z : Draw H d n | (n : ℝ)^4 ≤ M z ^ 4}
  have hprob : μ.real bad ≤ C * 3^q / (n : ℝ)^2 := by
    have hm := mul_meas_ge_le_integral_of_nonneg (μ := μ) (f := fun z => M z ^ 4)
      (ae_of_all _ fun _ => by positivity) hint ((n : ℝ)^4)
    change (n : ℝ)^4 * μ.real bad ≤ _ at hm
    have hbnd := hm.trans (hI.trans (mul_le_mul_of_nonneg_left hpoly hp.le))
    apply (le_div_iff₀ (sq_pos_of_pos hp)).2
    apply le_of_mul_le_mul_left (a := (n : ℝ)^2) _ (sq_pos_of_pos hp)
    calc
      _ = (n : ℝ)^4 * μ.real bad := by ring
      _ ≤ _ := hbnd
      _ = _ := by ring
  have hsub : {z : Draw H d n | ∃ χ : ℕ → Rows B, (∀ j ≤ s, ‖χ j‖ ≤ R) ∧
      (n : ℝ) < (E.scaledSecantSize p S s a l χ z)^k} ⊆ bad := by
    rintro z ⟨χ, hχ, hz⟩
    obtain ⟨t, ht, hv⟩ := E.layerIncrement_eq_slope p (prescribed S.η χ) s a l z
    have hm : (E.scaledSecantSize p S s a l χ z)^k ≤ M z := by
      simpa only [scaledSecantSize, hv] using hM z χ hχ t ht
    exact pow_le_pow_left₀ hp.le (hz.le.trans hm) 4
  calc
    _ ≤ μ bad := measure_mono hsub
    _ = ENNReal.ofReal (μ.real bad) := (ofReal_measureReal (measure_ne_top μ bad)).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal hprob

/-- A common width event gives quantitative secants throughout a fixed training horizon. -/
private theorem prescribed_layer_secants (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (t : ℕ) {u : ℝ} (hu : 0 < u) :
    ∃ e : ℝ, 0 < e ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ s ≤ t, ∀ χ : ℕ → Rows B,
      (∀ j ≤ s, ‖χ j‖ ≤ (n : ℝ) ^ e) → ∀ (a : Fin B) (l : Layer H),
        let D := E.layerIncrement p (prescribed S.η χ) s (z n) a l
        let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l (z n)
        |D| ≤ (n : ℝ) ^ (logitPower p l + u) ∧
          |D + S.η * (n : ℝ) ^ (logitPower p l) * K| ≤
            (n : ℝ) ^ (logitPower p l + u - freezeLoss p l) := by
  classical
  obtain ⟨k,hk⟩ := exists_nat_gt (1/u)
  have hku : 1 ≤ u * ((k+1 : ℕ) : ℝ) := by
    have h := (div_lt_iff₀ hu).mp hk
    push_cast
    nlinarith
  let I := Fin (t+1) × Fin B × Layer H
  obtain ⟨a₀,_,_⟩ := E.nonzero
  letI : Nonempty (Fin B) := ⟨a₀⟩
  have hi' (i : I) := E.prescribed_secant_moment_tail p hi hg hb hr S i.1.val i.2.1 i.2.2 (k+1)
  choose v hv ht using hi'
  let e := Finset.univ.inf' Finset.univ_nonempty v
  obtain ⟨i₀,_,he⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty v
  refine ⟨e, by rw [show e = v i₀ from he]; exact hv i₀, ?_⟩
  let bad (i : I) (n : ℕ) := {z : Draw H d n | ∃ χ : ℕ → Rows B,
    (∀ j ≤ i.1.val, ‖χ j‖ ≤ (n : ℝ)^(v i)) ∧
      (n : ℝ) < (E.scaledSecantSize p S i.1.val i.2.1 i.2.2 χ z)^(k+1)}
  have hgood (i : I) := ProgramsAS.ae_eventually_of_summable (A := bad i) (ht i) (widthLaw H d)
    (fun n z => z n) (fun n => measurable_pi_apply n)
    (fun n => Measure.infinitePi_map_eval (primitiveLaw H (d+1)) n)
  filter_upwards [ae_all_iff.2 hgood] with z hz
  filter_upwards [Filter.eventually_all.2 hz, eventually_ge_atTop (1 : ℕ)]
    with n hn hn₁ s hs χ hχ a l
  let i : I := (⟨s, Nat.lt_succ_of_le hs⟩, a, l)
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  have hp := zero_lt_one.trans_le h₁
  have hle : e ≤ v i := Finset.inf'_le v (Finset.mem_univ i)
  let M := E.scaledSecantSize p S s a l χ (z n)
  have hm : M^(k+1) ≤ n := le_of_not_gt (fun h => hn i
    ⟨χ, fun j hj => (hχ j hj).trans (Real.rpow_le_rpow_of_exponent_le h₁ hle), h⟩)
  have hM : M ≤ (n : ℝ)^u := by
    have hnon : 0 ≤ M := (mul_nonneg (Real.rpow_nonneg hp.le _) (abs_nonneg _)).trans (le_max_left _ _)
    apply (pow_le_pow_iff_left₀ hnon (Real.rpow_nonneg hp.le _) (Nat.succ_ne_zero k)).mp
    calc
      M^(k+1) ≤ (n : ℝ) := hm
      _ = (n : ℝ) ^ (1 : ℝ) := (Real.rpow_one _).symm
      _ ≤ (n : ℝ) ^ (u * ((k+1 : ℕ) : ℝ)) := Real.rpow_le_rpow_of_exponent_le h₁ hku
      _ = _ := Real.rpow_mul_natCast hp.le _ _
  have scale (w x : ℝ) (h : (n : ℝ)^(-w) * |x| ≤ (n : ℝ)^u) : |x| ≤ (n : ℝ)^(w+u) := by
    rw [Real.rpow_add hp]
    calc
      |x| = (n : ℝ)^w * ((n : ℝ)^(-w) * |x|) := by
        rw [← mul_assoc, ← Real.rpow_add hp, add_neg_cancel, Real.rpow_zero, one_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_left h (Real.rpow_nonneg hp.le _)
  let w := logitPower p l
  let loss := freezeLoss p l
  let D := E.layerIncrement p (prescribed S.η χ) s (z n) a l
  let K := NT.contraction E.φ E.data (E.routine S) 1 s (fun j => χ j.val) ((0 : Fin 1),a) l (z n)
  change max ((n : ℝ)^(-w) * |D|) ((n : ℝ)^(loss-w) * |D + S.η * (n : ℝ)^w * K|) ≤ _ at hM
  obtain ⟨hD,hK⟩ := max_le_iff.1 hM
  refine ⟨scale w D hD, ?_⟩
  rw [show loss-w = -(w-loss) by ring] at hK
  have h := scale (w-loss) _ hK
  rwa [show w-loss+u = w+u-loss by ring] at h

/-- Polynomial growth of each feedback coordinate gives a common input radius. -/
private theorem feedback_cube [Nonempty (Fin B)] (S : Schedule B) (t : ℕ) {b : ℝ} (hb : 0 < b) :
    ∃ v : ℝ, 0 < v ∧ ∀ᶠ n : ℕ in atTop, ∀ x : Rows B, ‖x‖ ≤ (n : ℝ) ^ v →
      ‖S.error t x‖ ≤ (n : ℝ) ^ b := by
  classical
  have h (a : Fin B) : ∃ v : ℝ, 0 < v ∧ ∀ᶠ n : ℕ in atTop, ∀ x : Rows B,
      ‖x‖ ≤ (n : ℝ) ^ v → |S.error t x a| ≤ (n : ℝ) ^ b := by
    obtain ⟨L,k,hk⟩ := S.regular t a
    have hp : Limits.PLn (fun x => S.error t x a) L k := hk
    obtain ⟨v,hv,hpoly⟩ := polynomial_cube (|S.error t 0 a| + |L|) (by positivity) (k+1) hb
    refine ⟨v,hv,?_⟩
    filter_upwards [hpoly] with n hn x hx
    apply (hp.growth x).trans
    apply le_trans _ hn
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith only [hx, norm_nonneg x]) _) (by positivity)
  choose v hv hh using h
  let u := Finset.univ.inf' Finset.univ_nonempty v
  obtain ⟨a,_,ha⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty v
  refine ⟨u, by rw [show u = v a from ha]; exact hv a, ?_⟩
  filter_upwards [Filter.eventually_all.2 hh, eventually_ge_atTop (1 : ℕ)] with n hn hn₁ x hx
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _)).2
  intro a
  rw [Real.norm_eq_abs]
  exact hn a x (hx.trans (Real.rpow_le_rpow_of_exponent_le h₁ (Finset.inf'_le v (Finset.mem_univ a))))

/-- Uniform finite Taylor transport on a cube of prescribed errors, including its next feedback read. -/
private theorem prescribed_tangent_cube (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (t : ℕ) (b : ℝ) (hb' : 0 < b) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ∀ χ : ℕ → Rows B,
      (∀ s < t, ‖χ s‖ ≤ (n : ℝ) ^ ε) →
        let T := prescribed S.η χ
        ‖S.error t (E.f p T t (z n))‖ ≤ (n : ℝ) ^ b ∧
          (‖χ t‖ ≤ (n : ℝ) ^ ε →
            ‖E.f p T (t+1) (z n) - E.f p T t (z n) +
              S.η • E.empiricalActiveOperator p S t (fun u => χ u.val) (z n)‖ ≤ (n : ℝ) ^ (-ε)) := by
  classical
  obtain ⟨a₀, _, _⟩ := E.nonzero
  letI : Nonempty (Fin B) := ⟨a₀⟩
  obtain ⟨v,hv,hfeedback⟩ := feedback_cube S t hb'
  obtain ⟨g,hg₀,hgap⟩ := tangent_gain_gap p hb hr
  let u := min (v/2) (g/4)
  have hu : 0 < u := lt_min (half_pos hv) (by positivity)
  have huv : u ≤ v/2 := min_le_left _ _
  have hug : u ≤ g/4 := min_le_right _ _
  obtain ⟨e,he,hsec⟩ := E.prescribed_layer_secants p hi hg hb hr S t hu
  let ε := min e u
  have hεu : ε ≤ u := min_le_right _ _
  let N := (H+1)+1
  have hC := ((tendsto_rpow_atTop hu).comp tendsto_natCast_atTop_atTop).eventually_ge_atTop
    (1 + (t : ℝ) * N + N)
  refine ⟨ε, lt_min he hu, ?_⟩
  filter_upwards [hsec, E.initial_logit_subpower p hi S hu] with z hz hbase
  filter_upwards [hz, hbase, hC, hfeedback, eventually_ge_atTop (1 : ℕ)]
    with n hn h₀ hnC hfb hn₁ χ hprev
  have h₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn₁
  have hp := zero_lt_one.trans_le h₁
  let R := (n : ℝ) ^ u
  change 1 + (t : ℝ) * N + N ≤ R at hnC
  have hR : 0 ≤ R := Real.rpow_nonneg hp.le _
  let T := prescribed S.η χ
  let F (s : ℕ) := E.f p T s (z n)
  have hwide : (n : ℝ) ^ ε ≤ (n : ℝ) ^ e :=
    Real.rpow_le_rpow_of_exponent_le h₁ (min_le_left _ _)
  have hstep (s : ℕ) (hs : s < t) (a : Fin B) :
      |F (s+1) a - F s a| ≤ (N : ℝ) * R := by
    have h := hn s hs.le χ fun j hj => (hprev j (hj.trans_lt hs)).trans hwide
    rw [show F (s+1) a - F s a = ∑ l, E.layerIncrement p T s (z n) a l from
      (E.sum_layerIncrement p T s (z n) a).symm]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    calc
      _ ≤ ∑ _ : Layer H, R := Finset.sum_le_sum fun l _ =>
        (h a l).1.trans (Real.rpow_le_rpow_of_exponent_le h₁ (by linarith only [(hgap l).1]))
      _ = _ := by simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, N]
  constructor
  · apply hfb
    apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg hp.le _)).2
    intro a
    change ‖F t a‖ ≤ _
    rw [Real.norm_eq_abs]
    have hinit : |F 0 a| ≤ R := by
      have h := (norm_le_pi_norm (F 0) a).trans h₀
      simpa only [Real.norm_eq_abs] using h
    have hsum : |F t a - F 0 a| ≤ (t : ℝ) * ((N : ℝ) * R) := by
      rw [← Finset.sum_range_sub (fun s => F s a) t]
      apply (Finset.abs_sum_le_sum_abs _ _).trans
      calc
        _ ≤ ∑ _ ∈ Finset.range t, (N : ℝ) * R :=
          Finset.sum_le_sum fun s hs => hstep s (Finset.mem_range.1 hs) a
        _ = _ := by simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    calc
      |F t a| ≤ |F t a - F 0 a| + |F 0 a| := by
        have h := abs_add_le (F t a - F 0 a) (F 0 a)
        rwa [sub_add_cancel] at h
      _ ≤ (t : ℝ) * ((N : ℝ) * R) + R := add_le_add hsum hinit
      _ = (1 + (t : ℝ)*N) * R := by ring
      _ ≤ R * R := mul_le_mul_of_nonneg_right (by linarith only [hnC, Nat.cast_nonneg (α := ℝ) N]) hR
      _ ≤ _ := by
        change (n : ℝ)^u * (n : ℝ)^u ≤ (n : ℝ)^v
        rw [← Real.rpow_add hp]
        exact Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)
  · intro hlast
    have h := hn t le_rfl χ (fun j hj => by
      rcases lt_or_eq_of_le hj with hj | rfl
      · exact (hprev j hj).trans hwide
      · exact hlast.trans hwide)
    apply (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg hp.le _)).2
    intro a
    let K (l : Layer H) := NT.contraction E.φ E.data (E.routine S) 1 t (fun j => χ j.val)
      ((0 : Fin 1),a) l (z n)
    let D (l : Layer H) := E.layerIncrement p T t (z n) a l
    have herr (l : Layer H) : |D l + S.η * (if logitPower p l = 0 then K l else 0)| ≤
        (n : ℝ) ^ (u-g) := by
      by_cases ha : logitPower p l = 0
      · rw [if_pos ha]
        have hl := (h a l).2
        change |D l + S.η * (n : ℝ) ^ (logitPower p l) * K l| ≤ _ at hl
        rw [ha, Real.rpow_zero, mul_one, zero_add] at hl
        exact hl.trans (Real.rpow_le_rpow_of_exponent_le h₁
          (sub_le_sub_left ((hgap l).2.1 ha) u))
      · rw [if_neg ha, mul_zero, add_zero]
        exact (h a l).1.trans (Real.rpow_le_rpow_of_exponent_le h₁
          (by linarith only [(hgap l).2.2 ha]))
    change |F (t+1) a - F t a + S.η * E.empiricalActiveOperator p S t (fun j => χ j.val) (z n) a| ≤ _
    rw [show F (t+1) a - F t a = ∑ l, D l from (E.sum_layerIncrement p T t (z n) a).symm]
    simp only [empiricalActiveOperator, active_iff_zero_gain, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply (Finset.abs_sum_le_sum_abs _ _).trans
    calc
      _ ≤ ∑ _ : Layer H, (n : ℝ) ^ (u-g) := Finset.sum_le_sum fun l _ => herr l
      _ = (N : ℝ) * (n : ℝ) ^ (u-g) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, N]
      _ ≤ R * (n : ℝ) ^ (u-g) := mul_le_mul_of_nonneg_right
        (by linarith only [hnC, mul_nonneg (Nat.cast_nonneg (α := ℝ) t) (Nat.cast_nonneg N)]) (by positivity)
      _ ≤ _ := by
        change (n : ℝ)^u * (n : ℝ)^(u-g) ≤ (n : ℝ)^(-ε)
        rw [← Real.rpow_add hp]
        exact Real.rpow_le_rpow_of_exponent_le h₁ (by linarith)

/-- The Taylor estimate transfers to feedback one causal prefix at a time. -/
theorem finite_tangent_transport (hi : p.InitStable) (hg : p.InitFaithful)
    (hb : p.TrainBounds) (hr : 0 < p.r) (S : Schedule B) (t : ℕ) :
    let χ := fun {n : ℕ} (z : Draw H d n) (u : Fin (t+1)) => S.error u.val (E.f p S u.val z)
    (∀ ε : ℝ, 0 < ε → ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ‖χ (z n)‖ ≤ (n : ℝ) ^ ε) ∧
      Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
        S.η • E.empiricalActiveOperator p S t (χ z) z‖) := by
  let χ {n : ℕ} (z : Draw H d n) (s : ℕ) := S.error s (E.f p S s z)
  have hsignal (s : ℕ) (b : ℝ) (hb' : 0 < b) :
      ∀ᵐ z ∂widthLaw H d, ∀ᶠ n : ℕ in atTop, ‖χ (z n) s‖ ≤ (n : ℝ) ^ b := by
    induction s using Nat.strong_induction_on generalizing b with
    | _ s ih =>
      obtain ⟨ε, hε, hcube⟩ := E.prescribed_tangent_cube p hi hg hb hr S s b hb'
      have hprev := ae_all_iff.2 (fun u : Fin s => ih u.val u.isLt ε hε)
      filter_upwards [hprev, hcube] with z hprev' hC
      filter_upwards [Filter.eventually_all.2 hprev', hC] with n hn h
      have hread := (h (χ (z n)) (fun i hi' => hn ⟨i, hi'⟩)).1
      simpa only [χ, E.f_prescribed p S] using hread
  have hall (ε : ℝ) (hε : 0 < ε) := ae_all_iff.2
    (fun u : Fin (t+1) => hsignal u.val ε hε)
  constructor
  · intro ε hε
    filter_upwards [hall ε hε] with z hz
    filter_upwards [Filter.eventually_all.2 hz] with n hn
    exact (pi_norm_le_iff_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) ε)).2 hn
  · obtain ⟨ε, hε, hcube⟩ := E.prescribed_tangent_cube p hi hg hb hr S t 1 one_pos
    have hrate : Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε)) atTop (𝓝 0) :=
      (tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop
    unfold Vanishes
    filter_upwards [hall ε hε, hcube] with z hz hC
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hrate
    · exact Filter.Eventually.of_forall fun _ => norm_nonneg _
    · filter_upwards [Filter.eventually_all.2 hz, hC] with n hn h
      have he := (h (χ (z n)) (fun s hs => hn ⟨s, Nat.lt_succ_of_lt hs⟩)).2 (hn (Fin.last t))
      simpa only [χ, E.f_prescribed p S] using he

end Experiment
end TensorEngine.TP4bLimits
