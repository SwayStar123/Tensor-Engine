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
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Passes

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

open private primitive_rows_succ RowLine RowLine.ofProgram RowLine.next RowLine.regValue
  vectorValue snocRow from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- Only saturated output-gain inequalities contribute to the frozen tangent sum [eq:delflimit]. -/
theorem active_operator_update (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) (S : Schedule B) (t : ℕ) :
    Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
      S.η • E.activeOperator p t (fun u => S.error u.val (E.f p S u.val z))‖) := by
  let χ {n : ℕ} (z : Draw H d n) (u : Fin (t+1)) := S.error u.val (E.f p S u.val z)
  obtain ⟨ε, hε, hcube⟩ := E.frozen_contraction_cube p S t
  obtain ⟨henv, htransport⟩ := E.finite_tangent_transport p hi hg hb hr S t
  have hrate : Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε)) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop
  unfold Vanishes at htransport ⊢
  filter_upwards [henv ε hε, hcube, htransport] with z hχ hC hT
  let K (n : ℕ) := E.activeOperator p t (χ (z n))
  let C (n : ℕ) := E.empiricalActiveOperator p S t (χ (z n)) (z n)
  have hnorm : Tendsto (fun n => ‖K n - C n‖) atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hrate
    · exact Filter.Eventually.of_forall fun n => norm_nonneg _
    · filter_upwards [hχ, hC] with n hn h
      exact h _ hn
  have hD : Tendsto (fun n => K n - C n) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr hnorm
  have hF : Tendsto (fun n => E.f p S (t+1) (z n) - E.f p S t (z n) + S.η • C n)
      atTop (𝓝 0) := tendsto_zero_iff_norm_tendsto_zero.mpr hT
  apply tendsto_zero_iff_norm_tendsto_zero.mp
  have hsum := hF.add (hD.const_smul S.η)
  simp only [smul_zero, add_zero] at hsum
  refine hsum.congr fun n => ?_
  change _ + S.η • C n + S.η • (K n - C n) = _ + S.η • K n
  rw [smul_sub]
  abel

/-- Frozen active tangent contributions give an operator of the error history [eqn:memoryfulkernelupdate]. -/
theorem positive_operator (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) : E.OperatorRegime p := by
  refine ⟨E.activeOperator p, ?_, E.active_operator_update p hi hg hb hr⟩
  constructor
  · intro q hq t χ
    funext a
    simp [activeOperator, NT.operator, NT.response, NT.timeIndex, hq]
  · intro q hq t χ
    funext a
    simp [activeOperator, NT.operator, NT.response, NT.timeIndex, hq]

/-- Squared ReLU after an inactive second matrix gives power four with just one active matrix. -/
theorem inactive_layer_power :
    let q : AbcdParam 2 := ⟨![0, 0, 1], ![0, 1/2, 0], ![0, 2, 1], 1⟩
    q.radius 0 = 0 ∧ q.radius 1 = 1 ∧ q.radius 2 = 1 ∧ q.outInit = 1 ∧
      featurePower (H := 1) q 2 = 4 := by
  norm_num [featurePower, AbcdParam.radius, AbcdParam.outInit, Fin.sum_univ_succ,
    Fin.last, Fin.castSucc, Fin.succ]

/-- The product law has a nonempty almost-sure event for any path-independent claim it supports. -/
theorem of_ae_widthLaw {q : Prop} (hq : ∀ᵐ _ ∂widthLaw H d, q) : q := by
  letI : IsProbabilityMeasure (widthLaw H d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨_, h⟩ := hq.exists
  exact h

/-- At unit readout exponent the executed history is μP with width-dependent gains. -/
theorem history_eq_mu_gains (hi : p.InitStable) (hg : p.InitFaithful)
    (ho : p.outInit = 1) (S : Schedule B) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (t : ℕ) :
    history p E.φ E.data (E.routine S) 0 (plain H d) z t =
      history (AbcdParam.mup (H+1)) E.φ E.data (E.routine S) 0
        (fun _ _ _ _ l => ((n : ℝ) ^ (-p.radius l))⁻¹) z t := by
  let m := AbcdParam.mup (H+1)
  obtain ⟨hm, hmQ, hmHidden, hmLast, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
  change m.InitStable at hm
  change m.InitFaithful at hmQ
  change (∀ l : Fin (H+1), m.radius l.castSucc = 0) at hmHidden
  change m.radius (Fin.last (H+1)) = 0 at hmLast
  have hmOut' : m.outInit = 1 := by
    simp only [sub_zero] at hmOut
    exact hmOut
  have hinit (l : Layer H) : p.a l + p.b l = m.a l + m.b l := by
    rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
    · exact (hi.1 j).trans (hm.1 j).symm
    · exact ho.trans hmOut'.symm
  have hgrad (l : Layer H) : p.d l - p.a l = m.d l - m.a l := by
    rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
    · rw [hg.1 j, hmQ.1 j, ho, hmOut']
      ring
    · simp only [hg.2, hmQ.2, sub_self]
  have hstep (l : Layer H) : (n : ℝ) ^ (-(m.a l + m.c l)) * (n : ℝ) ^ (-p.radius l) =
      (n : ℝ) ^ (-(p.a l + p.c l)) := by
    have hrad : m.radius l = 0 := by
      rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
      · exact hmHidden j
      · exact hmLast
    have hexp : -(m.a l + m.c l) + -p.radius l = -(p.a l + p.c l) := by
      unfold AbcdParam.radius at hrad ⊢
      linarith
    have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
    rw [← Real.rpow_add hn', hexp]
  have hraw (s : ℕ) (past : Fin (s+1) → Weights H d n) (e : Edge H d n) :
      rawUpdate p E.φ E.data (E.routine S) s past e =
        rawUpdate m E.φ E.data (E.routine S) s past e := by
    simp only [rawUpdate, optimizerInput, hgrad e.layer]
  change history p E.φ E.data (E.routine S) 0 (plain H d) z t =
    history m E.φ E.data (E.routine S) 0 (fun _ _ _ _ l => ((n : ℝ) ^ (-p.radius l))⁻¹) z t
  induction t with
  | zero =>
    funext s e
    simp only [history, initial, hinit e.layer]
  | succ t ih =>
    simp only [history, ih, hraw, plain, sub_zero, one_mul, div_one, div_inv_eq_mul]
    congr 1
    funext e
    rw [← hstep e.layer]
    ring

/-- Strict slack in both readout powers absorbs the two row factors in each summand. -/
theorem inactive_logit_decay (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (ho : ¬ p.ActiveOutput) (S : Schedule B) (t : ℕ) :
    Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖) := by
  let o := p.radius (Fin.last (H+1))
  have hor : 0 < o := lt_of_le_of_ne (hb.1 _) (fun h => ho (Or.inl h.symm))
  have htr : 1 < p.outInit + p.r :=
    lt_of_le_of_ne hb.2.1 (fun h => ho (Or.inr h.symm))
  let ε := min o (p.outInit + p.r - 1) / 4
  have hε : 0 < ε := div_pos (lt_min hor (sub_pos.mpr htr)) (by norm_num)
  have h₁ : 2*ε-o < 0 := by
    dsimp [ε]
    linarith [min_le_left o (p.outInit+p.r-1)]
  have h₂ : 1+2*ε-p.outInit-p.r < 0 := by
    dsimp [ε]
    linarith [min_le_right o (p.outInit+p.r-1)]
  have hr : 0 ≤ p.r := (Finset.le_inf'_iff _ _).2 fun j _ => hb.1 j.castSucc
  have hl (j : Fin (H+1)) : p.r ≤ p.radius j.castSucc :=
    Finset.inf'_le _ (Finset.mem_univ j)
  filter_upwards [E.normalized_row_envelope p hi hg hb S t (Fin.last H) true hr
    (fun j _ => hl j) hε] with z hz
  apply squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) _
    (by simpa only [zero_add] using
      (AdamSdeLimit.tendsto_nat_rpow_zero h₁).add (AdamSdeLimit.tendsto_nat_rpow_zero h₂))
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hnpos
  apply (pi_norm_le_iff_of_nonneg (by positivity)).2
  intro a
  let W := E.weights p S t (z n)
  let V := initial p (z n)
  let x := fun i => E.feature true (Fin.last H) W i a
  let y := fun i => E.feature true (Fin.last H) V i a
  have hterm (i : Fin n) :
      |W (.output i) * x i - V (.output i) * y i| ≤
        (n : ℝ)^(ε-1-o) * (n : ℝ)^ε + (n : ℝ)^(ε-p.outInit) * (n : ℝ)^(ε-p.r) := by
    rw [show W (.output i) * x i - V (.output i) * y i =
      (W (.output i)-V (.output i)) * x i + V (.output i) * (x i-y i) by ring]
    refine (abs_add_le _ _).trans ?_
    simp only [abs_mul]
    exact add_le_add
      (mul_le_mul (hn i).2.2 ((hn i).1 a).1 (abs_nonneg _) (Real.rpow_nonneg hn'.le _))
      (mul_le_mul (hn i).2.1 ((hn i).1 a).2.2 (abs_nonneg _) (Real.rpow_nonneg hn'.le _))
  rw [Real.norm_eq_abs]
  change |logits E.φ E.data W a - logits E.φ E.data V a| ≤ _
  simp only [logits, Ops.linear_apply, mul_one, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum (fun i _ => hterm i)).trans ?_)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  apply le_of_eq
  calc
    _ = (n : ℝ)^(1 : ℝ) * ((n : ℝ)^(ε-1-o) * (n : ℝ)^ε +
        (n : ℝ)^(ε-p.outInit) * (n : ℝ)^(ε-p.r)) := by rw [Real.rpow_one]
    _ = _ := by
      rw [mul_add, ← Real.rpow_add hn', ← Real.rpow_add hn',
        ← Real.rpow_add hn', ← Real.rpow_add hn']
      congr 1 <;> congr 1 <;> ring

/-- At a nonzero example a test dominating the Jacobian square has positive tangent integral. -/
private theorem tangent_test_pos (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (l : Layer H)
    (F : NT.SiteValues 0 B → ℝ) (hF : NT.SitePL F) (hdom : ∀ v, v (0,a)^2 ≤ F v) :
    0 < ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l := by
  classical
  let q := AbcdParam.ntp (H+1)
  obtain ⟨hi, hg, hh, ho, _⟩ := uniform_self (H := H) (1/2) (by norm_num) (by norm_num)
  change q.InitStable at hi
  change q.InitFaithful at hg
  change ∀ j : Fin (H+1), q.radius j.castSucc = 1/2 at hh
  change q.radius (Fin.last (H+1)) = 0 at ho
  have hr : 1/2 ≤ q.r := (Finset.le_inf'_iff _ _).2 fun j _ => (hh j).ge
  have hb : q.TrainBounds := by
    refine ⟨?_, by linarith [hi.2], ?_⟩
    · intro j
      rcases Fin.eq_castSucc_or_eq_last j with ⟨k, rfl⟩ | rfl
      · rw [hh k]
        norm_num
      · exact ho.ge
    · norm_num [q, AbcdParam.ntp, AbcdParam.uniform, Fin.last]
  obtain ⟨ε, hε, hlow⟩ := E.attainable_optimizer_inputs q hi hg hb 0 a ha
  let S := singleProbe a (ε/2)
  obtain ⟨c, hc, hL⟩ := hlow _ (half_pos hε) (half_lt_self hε) 0 le_rfl l
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A,hA⟩ := NT.jacobian_readout E.φ E.data (E.routine S) hs 1 l F hF
  rw [← NT.jacobian_readout_ket E.φ E.data (E.routine S) hs 1 l F hF A hA]
  have hZ (n : ℕ) : MeasurePreserving (fun z : (m : ℕ) → Draw H d m => z n)
      (widthLaw H d) (primitiveLaw H (d+1) n) :=
    measurePreserving_eval_infinitePi (fun m => primitiveLaw H (d+1) m) n
  obtain ⟨z, hz, hlim⟩ := (hL.and (A.ae _ hZ)).exists
  apply hc.trans_le (ge_of_tendsto hlim ?_)
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  let J := NT.baseTangent (T := 0) E.φ E.data 1 (z n)
  have hgrad (e : Edge H d n) :
      optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n)) e = -J e (0,a) := by
    simp [J, S, singleProbe, routine, optimizerInput, NT.baseTangent, q, ite_mul]
  change c ≤ layerMeanSq (optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n))) l at hn
  simp only [layerMeanSq, hgrad, neg_sq] at hn
  let N := layerSum (d := d) (n := n) (fun _ => 1) l
  let D := (n : ℝ) ^ (2 * NT.countExponent l)
  have hD : 0 < D := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hnpos) _
  have hcount : D ≤ N := by
    obtain ⟨j, _⟩ := ha
    have hdNat : 1 ≤ d := (Nat.zero_le j.val).trans_lt j.isLt
    have hd : (1 : ℝ) ≤ d := by exact_mod_cast hdNat
    have hhf : 2 * (1/2 : ℝ) = 1 := by norm_num
    by_cases h0 : l.val = 0
    · simpa [D, N, NT.countExponent, layerSum, h0, hhf, nsmul_eq_mul] using
        (le_mul_of_one_le_right (Nat.cast_nonneg n : (0 : ℝ) ≤ n) hd)
    · by_cases hmid : l.val ≤ H
      · have hne : l ≠ Fin.last (H+1) := by
          intro he
          rw [he] at hmid
          exact (Nat.not_succ_le_self H) hmid
        simp [D, N, NT.countExponent, layerSum, h0, hmid, hne, nsmul_eq_mul, Real.rpow_two, pow_two]
      · have he : l = Fin.last (H+1) := Fin.ext (by
          have := l.isLt
          change l.val = H+1
          omega)
        have hout : l.val = 0 ∨ l = Fin.last (H+1) := Or.inr he
        have hboundary : NT.countExponent l = 1/2 := if_pos hout
        simp [D, N, hboundary, layerSum, h0, hmid, hhf, nsmul_eq_mul]
  have hmono : layerSum (fun e => (J e (0,a))^2) l ≤ layerSum (fun e => F (J e)) l := by
    unfold layerSum
    split
    · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
    · split
      · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
      · exact Finset.sum_le_sum fun j _ => hdom _
  rw [hA n hnpos]
  apply (le_div_iff₀ hD).2
  exact (mul_le_mul_of_nonneg_left hcount hc.le).trans
    (((le_div_iff₀ (hD.trans_le hcount)).1 hn).trans hmono)

/-- A nonzero limiting logit coordinate witnesses nontriviality on the product law. -/
theorem nontrivial_of_coordinate (S : Schedule B) (a : Fin B) {v : ℝ} (hv : v ≠ 0)
    (h : Vanishes (fun _ z => E.f p S 1 z a - E.f p S 0 z a - v)) : E.Nontrivial p := by
  refine ⟨S, 1, ?_⟩
  intro hzero
  obtain ⟨z, hz, hd⟩ := ((tends_of_vanishes_sub h).and hzero).exists
  have hvec : Tendsto (fun n => E.f p S 1 (z n) - E.f p S 0 (z n)) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr hd
  exact hv (tendsto_nhds_unique hz (((continuous_apply a).tendsto (0 : Rows B)).comp hvec))

/-- A scalar optimizer applied to one masked column gives a PL diagonal test on the tangent field. -/
private theorem diagonal_site_pl (l : Layer H) (a : Fin B) (g : ℝ → ℝ)
    (hg : Blocks.PLx (fun w : Rows 1 => g (w 0))) :
    NT.SitePL (fun v : NT.SiteValues 0 B => v (0,a) * g (v (0,a))) := by
  classical
  let R : Routine H B := ⟨1, fun _ _ w => g (w 0), fun _ _ _ => 0⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then 1 else 0
  have hf := (NT.response_tests (T := 0) R l 0 hg χ).1 (0,a)
  simpa [NT.response, NT.timeIndex, R, χ, ite_mul] using hf

/-- Sign preservation gives a strictly positive diagonal contraction in each layer. -/
private theorem masked_operator_pos (l : Layer H) (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) :
    0 < NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q 0
      (fun _ b => if b = a then 1 else 0) (0,a) l := by
  classical
  let μ := NT.tangent H 0 E.φ E.data 1 l
  let g := fun x : ℝ => E.Q l 0 (fun _ => x)
  have hg : Blocks.PLx (fun w : Rows 1 => g (w 0)) :=
    Blocks.PLx.comp_pl (E.optimizer.regular l 0) (fun _ => Blocks.PLx.coord (0 : Fin 1))
  have hpos (x : ℝ) (hx : x ≠ 0) : 0 < x * g x := by
    have hsg : SignType.sign (g x) = SignType.sign x := E.optimizer.first l x
    rcases lt_or_gt_of_ne hx with h | h
    · exact mul_pos_of_neg_of_neg h (sign_eq_neg_one_iff.mp (hsg.trans (sign_neg h)))
    · exact mul_pos h (sign_eq_one_iff.mp (hsg.trans (sign_pos h)))
  have hnon (x : ℝ) : 0 ≤ x * g x := by
    by_cases h : x = 0
    · simp [h]
    · exact (hpos x h).le
  let J := fun v : NT.SiteValues 0 B => v (0,a)
  have h₁ : 0 < ∫ v, J v * J v ∂μ :=
    E.tangent_test_pos a ha l _ (diagonal_site_pl l a id (Blocks.PLx.coord 0))
      (fun v => by simp [J, pow_two])
  have h₂ : 0 < ∫ v, J v * (J v + g (J v)) ∂μ :=
    E.tangent_test_pos a ha l _ (diagonal_site_pl l a (fun x => x + g x)
      ((Blocks.PLx.coord (0 : Fin 1)).add hg)) (fun v => by
        change J v ^ 2 ≤ J v * (J v + g (J v))
        nlinarith only [hnon (J v)])
  have hi₁ : Integrable (fun v => J v * J v) μ := Integrable.of_integral_ne_zero h₁.ne'
  have hi₂ : Integrable (fun v => J v * (J v + g (J v))) μ := Integrable.of_integral_ne_zero h₂.ne'
  have hi : Integrable (fun v => J v * g (J v)) μ := (hi₂.sub hi₁).congr (ae_of_all _ fun v => by
    change J v * (J v + g (J v)) - J v * J v = J v * g (J v)
    ring)
  have hmass := (integral_pos_iff_support_of_nonneg (fun v => mul_self_nonneg (J v)) hi₁).1 h₁
  have hresponse : 0 < ∫ v, J v * g (J v) ∂μ := by
    apply (integral_pos_iff_support_of_nonneg (fun v => hnon (J v)) hi).2
    apply hmass.trans_le (measure_mono ?_)
    intro v hv
    change J v * J v ≠ 0 at hv
    exact (hpos _ (left_ne_zero_of_mul hv)).ne'
  simpa [J, g, μ, NT.operator, NT.response, NT.timeIndex, ite_mul] using hresponse

/-- At positive radius an active layer makes the masked tangent sum strictly positive. -/
theorem active_probe_nontrivial (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) (ha : p.ActiveOutput) : E.Nontrivial p := by
  classical
  obtain ⟨a, j, hj⟩ := E.nonzero
  let S : Schedule B := ⟨1, fun _ _ b => if b = a then 1 else 0, fun _ _ => Blocks.PLx.const _⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then 1 else 0
  let active (l : Layer H) := (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
    (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1)
  let term (l : Layer H) := if active l then
    NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q 0 χ (0,a) l else 0
  have hpos (l : Layer H) := E.masked_operator_pos l a ⟨j, hj⟩
  have hnon (l : Layer H) : 0 ≤ term l := by
    by_cases h : active l
    · simpa only [term, if_pos h] using (hpos l).le
    · simp only [term, if_neg h, le_refl]
  obtain ⟨l, hl⟩ : ∃ l, active l := by
    rcases ha with h | h
    · exact ⟨_, Or.inl ⟨rfl,h⟩⟩
    · obtain ⟨i, _, he⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
        (fun i : Fin (H+1) => p.radius i.castSucc)
      change p.r = p.radius i.castSucc at he
      exact ⟨i.castSucc, Or.inr ⟨Fin.castSucc_ne_last i, he ▸ h⟩⟩
  have hK : 0 < E.activeOperator p 0 χ a := by
    change 0 < ∑ k, term k
    have ht : 0 < term l := by simpa only [term, if_pos hl] using hpos l
    exact ht.trans_le (Finset.single_le_sum (fun k _ => hnon k) (Finset.mem_univ l))
  apply E.nontrivial_of_coordinate p S a (neg_ne_zero.mpr hK.ne')
  have hlim := E.active_operator_update p hi hg hb hr S 0
  filter_upwards [hlim] with z hz
  have hv : Tendsto (fun n => E.f p S 1 (z n) - E.f p S 0 (z n) + E.activeOperator p 0 χ)
      atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    simpa only [S, Nat.zero_add, one_smul, χ] using hz
  have hva : Tendsto (fun n => E.f p S 1 (z n) a - E.f p S 0 (z n) a + E.activeOperator p 0 χ a)
      atTop (𝓝 0) := ((continuous_apply a).tendsto (0 : Rows B)).comp hv
  simpa only [sub_neg_eq_add] using hva

end Experiment
end TensorEngine.TP4bLimits
