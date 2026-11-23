import Batteries.Tactic.OpenPrivate
import TensorEngine.Proofs.TP4Class.Analytic.FirstStep
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.Programs.Training.Law
import TensorEngine.Proofs.Programs.Initial.Limit
import TensorEngine.Soundness.Vec
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.Calculus.TangentCone.Real
import TensorEngine.Proofs.Limits.Netsor
import TensorEngine.Proofs.Limits.PseudoLipschitz
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory Programs
open scoped BigOperators Topology

variable {k d : ℕ}

def DiagonalWitness (N : Network k d) (l : Layer k) (kind : Feature) (t : ℕ) : Prop :=
  ∃ (ξ : Input d) (a c : ℝ), ξ ≠ 0 ∧ 0 < a ∧ c ≠ 0 ∧
    AtLimit (gramChange N kind (probe ξ a) t l ξ ξ) c

/-- Constancy on the right half-line forces zero curvature at its endpoint. -/
private theorem exists_pos_of_curvature {F : ℝ → ℝ} (hF : ContDiffAt ℝ 2 F 0)
    (h₂ : iteratedDeriv 2 F 0 ≠ 0) : ∃ a : ℝ, 0 < a ∧ F a - F 0 ≠ 0 := by
  by_contra h
  have heq : Set.EqOn F (fun _ => F 0) (Set.Ici 0) := by
    intro a ha
    have ha' : 0 ≤ a := ha
    rcases eq_or_lt_of_le ha' with hzero | hpos
    · rw [← hzero]
    · apply sub_eq_zero.mp
      by_contra hne
      exact h ⟨a, hpos, hne⟩
  have hzero : (0 : ℝ) ∈ Set.Ici 0 := Set.mem_Ici.mpr le_rfl
  apply h₂
  calc
    iteratedDeriv 2 F 0 = iteratedDerivWithin 2 F (Set.Ici 0) 0 :=
      (iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Ici 0) hF hzero).symm
    _ = iteratedDerivWithin 2 (fun _ : ℝ => F 0) (Set.Ici 0) 0 :=
      iteratedDerivWithin_congr (n := 2) heq hzero
    _ = 0 := by rw [iteratedDerivWithin_const, if_neg (Nat.succ_ne_zero 1)]

/-- Curvature of the same-input feature energy, thm:d2LambdaGammaRec and thm:prefeaturekernelmoves [MP:918–969]. -/
theorem immediate_diagonal (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) (l : Layer k) (hl : prefixRate p l = 0) :
    ∀ᶠ φ in paperActivations, ∀ kind, DiagonalWitness (model p d φ) l kind 1 := by
  have hmin : p.r ≤ prefixRate p l := by
    unfold prefixRate
    have hne : (Finset.univ.filter (· ≤ l)).Nonempty := ⟨l, by simp⟩
    exact (Finset.le_inf'_iff hne p.layerR).mpr fun i _ =>
      Finset.inf'_le p.layerR (Finset.mem_univ i)
  rw [hl] at hmin
  have hr : p.r = 0 := le_antisymm hmin hp.2.1
  filter_upwards [smooth_paper, first_energy_curvature p d hp hn l hl] with φ hφ hcurvature
  obtain ⟨ξ, hx, hcurvature⟩ := hcurvature
  intro kind
  let F : ℝ → ℝ := fun a => energy kind (firstMoments (model p d φ) ξ a l)
  have hF : ContDiffAt ℝ 2 F 0 ∧ 0 < iteratedDeriv 2 F 0 := hcurvature kind
  obtain ⟨a, ha, hc⟩ := exists_pos_of_curvature hF.1 (ne_of_gt hF.2)
  exact ⟨ξ, a, F a - F 0, hx, ha, hc, first_energy_limit (model p d φ) hφ hp hr hn ξ a kind l⟩

inductive LagTest (k : ℕ) where
  | diagonal (l : Layer k) (kind : Feature)
  | overlap

def LagTest.layer : LagTest k → Layer k
  | .diagonal l _ => l
  | .overlap => Fin.last k

/-- Compare the second-step row with either itself or its frozen initial value. -/
def lagChange (N : Network k d) (ξ : Input d) (a : ℝ) :
    LagTest k → ℕ → Statistic k d
  | .diagonal l kind, t => gramChange N kind (probe ξ a) t l ξ ξ
  | .overlap, t => fun _ z => Programs.Training.gram
      ((initWeights N.param z).x N.act ξ (Fin.last k)) (change N .post (probe ξ a) t (Fin.last k) ξ z)

/-- Polarizing a diagonal separates the frozen overlap from the squared displacement. -/
private theorem lag_overlap_of_limits (N : Network k d) (ξ : Input d) (a : ℝ) (t : ℕ)
    {D S : ℝ} (hD : AtLimit (gramChange N .post (probe ξ a) t (Fin.last k) ξ ξ) D)
    (hS : AtLimit (fun _ z => Soundness.rms (change N .post (probe ξ a) t (Fin.last k) ξ z) ^ 2) S) :
    AtLimit (lagChange N ξ a .overlap t) ((D - S) / 2) := by
  filter_upwards [hD, hS] with z hDz hSz
  refine ((hDz.sub hSz).div_const 2).congr fun n => ?_
  let x := (state N (probe ξ a) t (z n)).x N.act ξ (Fin.last k)
  let y := (initWeights N.param (z n)).x N.act ξ (Fin.last k)
  change ((Training.gram x x - Training.gram y y) - Soundness.rms (x - y) ^ 2) / 2 =
    Training.gram y (x - y)
  have hs (i : Fin n) : (x i - y i) ^ 2 = x i * x i - y i * y i - 2 * (y i * (x i - y i)) := by ring
  rw [Soundness.rms_sq]
  simp only [Training.gram, Pi.sub_apply, hs, Finset.sum_sub_distrib, ← Finset.mul_sum]
  ring

/-- Raising only the readout step cost freezes the same first-step body on every prefix. -/
private theorem lag_first_zero (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hn : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _))
    (ξ : Input d) (a : ℝ) (test : LagTest k) : AtLimit (lagChange N ξ a test 1) 0 := by
  let p := N.param
  let s := p.initCost (Fin.last _)
  let q := p.stepCost (Fin.last _)
  let v : AbcParam (k + 1) :=
    ⟨Fin.lastCases (motive := fun _ => ℝ) (p.a (Fin.last _) + (s - q) / 2) (fun l => p.a l.castSucc),
     Fin.lastCases (motive := fun _ => ℝ) (p.b (Fin.last _) - (s - q) / 2) (fun l => p.b l.castSucc), p.c⟩
  have hi (j) : v.initCost j = p.initCost j := by
    refine Fin.lastCases (motive := fun t => v.initCost t = p.initCost t) ?_ (fun l => ?_) j
    · simp only [v, AbcParam.initCost, Fin.lastCases_last]
      ring
    · simp only [v, AbcParam.initCost, Fin.lastCases_castSucc]
  have hb (l : Layer k) : v.stepCost l.castSucc = p.stepCost l.castSucc := by
    simp only [v, AbcParam.stepCost, Fin.lastCases_castSucc]
  have hvq : v.stepCost (Fin.last _) = s := by
    simp only [v, q, AbcParam.stepCost, Fin.lastCases_last]
    ring
  have hq : 1 ≤ q := hp.2.2.1
  have hgap : q < s := hn
  have hs : 1 / 2 < v.initCost (Fin.last _) := by
    rw [hi]
    change 1 / 2 < s
    linarith only [hq, hgap]
  have hrate (l : Layer k) : s - q ≤ v.layerR l := by
    have h : 0 ≤ p.layerR l := le_trans hp.2.1 (Finset.inf'_le _ (Finset.mem_univ l))
    change 0 ≤ min s q + p.bodyCost l at h
    rw [min_eq_right hgap.le] at h
    have hc : v.bodyCost l = p.bodyCost l := by simp only [AbcParam.bodyCost, hb]
    change s - q ≤ min (v.initCost (Fin.last _)) (v.stepCost (Fin.last _)) + v.bodyCost l
    rw [hi, hvq, hc]
    change s - q ≤ min s s + p.bodyCost l
    rw [min_self]
    linarith only [h]
  have hr : 0 < v.r := (sub_pos.mpr hgap).trans_le
    ((Finset.le_inf'_iff Finset.univ_nonempty v.layerR).2 fun i _ => hrate i)
  have hv : v.Pseudostable := by
    refine ⟨⟨fun l => (hi l.castSucc).trans (hp.1.1 l), hs.le⟩, hr.le, ?_, ?_⟩
    · rw [hvq]
      exact hq.trans hgap.le
    · change 1 ≤ v.initCost (Fin.last _) + v.r
      rw [hi]
      change 1 ≤ s + v.r
      linarith
  let M := model v d N.act
  let u := probe ξ a
  have hprefix (l : Layer k) : 0 < prefixRate v l := by
    have hne : (Finset.univ.filter (· ≤ l)).Nonempty := ⟨l, by simp⟩
    exact (sub_pos.mpr hgap).trans_le ((Finset.le_inf'_iff hne v.layerR).2 fun i _ => hrate i)
  have fixes (l : Layer k) := fixes_of_prefix_pos M hφ hv hs l (hprefix l)
  have init {n : ℕ} (z : Draw k d n) : initWeights v z = initWeights p z := by
    simp only [initWeights, hi]
  have same {n : ℕ} (z : Draw k d n) (l : Layer k) (kind : Feature) :
      vector M kind (state M u 1 z) l ξ = vector N kind (state N u 1 z) l ξ := by
    have hbody : (state M u 1 z).h N.act ξ l = (state N u 1 z).h N.act ξ l := by
      simp only [M, model, state, trajectory, Weights.h, Weights.step, init, hb, p]
    cases kind with
    | pre => exact hbody
    | post => exact funext fun i => congrArg N.act (congrFun hbody i)
  have initial {n : ℕ} (z : Draw k d n) (l : Layer k) (kind : Feature) :
      vector M kind (initWeights v z) l ξ = vector N kind (initWeights p z) l ξ := by
    cases kind <;> rw [init z] <;> rfl
  have diag (l : Layer k) (kind : Feature) : AtLimit (gramChange N kind u 1 l ξ ξ) 0 := by
    have h := fixes l kind .kernel u 1 ξ ξ
    filter_upwards [h] with z hz
    refine hz.congr fun n => ?_
    change gramChange M kind u 1 l ξ ξ n (z n) = gramChange N kind u 1 l ξ ξ n (z n)
    simp only [gramChange, same]
    rw [show vector M kind (initWeights M.param (z n)) l ξ = vector N kind (initWeights N.param (z n)) l ξ from
      initial (z n) l kind]
  cases test with
  | diagonal l kind => exact diag l kind
  | overlap =>
    have h := fixes (Fin.last k) .post .displacement u 1 ξ
    have hd : AtLimit (fun _ z => Soundness.rms (change N .post u 1 (Fin.last k) ξ z) ^ 2) 0 := by
      filter_upwards [h] with z hz
      refine hz.congr fun n => ?_
      change Soundness.rms (vector M .post (state M u 1 (z n)) (Fin.last k) ξ -
        vector M .post (initWeights v (z n)) (Fin.last k) ξ) ^ 2 = _
      rw [same, initial]
      rfl
    simpa only [sub_self, zero_div] using lag_overlap_of_limits N ξ a 1 (diag (Fin.last k) .post) hd

open private encode_initial_vector encoded_add encoded_congr from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- The master theorem supplies the fixed-rate limit before its small-rate expansion is used. -/
private theorem lag_test_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) (a : ℝ) (t : ℕ)
    (test : LagTest k) (hl : prefixRate N.param test.layer = 0) :
    ∃ c, AtLimit (lagChange N ξ a test t) c := by
  let u := probe ξ a
  let y (kind : Feature) (l : Layer k) : Rows k d := fun _ z =>
    vector N kind (initWeights N.param z) l ξ
  let δ (kind : Feature) (l : Layer k) : Rows k d := fun _ z => change N kind u t l ξ z
  have ey (kind : Feature) (l : Layer k) : EncodedRows N (y kind l) :=
    encode_initial_vector N hφ hp.1 kind l ξ
  have eδ (kind : Feature) (l : Layer k) (h : prefixRate N.param l = 0) : EncodedRows N (δ kind l) := by
    simpa only [h, widthScale, neg_zero, Real.rpow_zero, div_one, δ] using
      (encode_stage N hφ hp u t).1.changeRow kind l ξ
  have gramLimit (v w : Rows k d) (hv : EncodedRows N v) (hw : EncodedRows N w) :=
    represented_limit N hφ hp.1 hs _ (encode_row_gram N v w hv hw)
  cases test with
  | overlap => exact gramLimit _ _ (ey .post (Fin.last k)) (eδ .post (Fin.last k) hl)
  | diagonal l kind =>
    let x : Rows k d := fun _ z => vector N kind (state N u t z) l ξ
    have ex : EncodedRows N x := by
      apply encoded_congr N (encoded_add N (ey kind l) (eδ kind l hl))
      intro n hn z i
      dsimp only [x, y, δ, change, Pi.sub_apply]
      ring
    obtain ⟨b, hb⟩ := gramLimit _ _ ex ex
    obtain ⟨c, hc⟩ := gramLimit _ _ (ey kind l) (ey kind l)
    refine ⟨b - c, ?_⟩
    filter_upwards [hb, hc] with z h₁ h₀
    exact h₁.sub h₀

open private hasDerivAt_sigmaGelu geluSlope from TensorEngine.Proofs.TP4Class.Analytic.Activation

/-- Reflection makes the radial pairing positive even for the nonodd smoothed ReLU. -/
private theorem lag_reflected_slope : ∀ᶠ φ in paperActivations, ∀ x : ℝ, 0 < x →
    φ (-x) * deriv φ (-x) < φ x * deriv φ x := by
  rw [paperActivations, Filter.eventually_sup, Filter.eventually_pure]
  constructor
  · intro x hx
    have ht : 0 < Real.tanh x := by
      rw [Real.tanh_eq_sinh_div_cosh]
      exact div_pos (Real.sinh_pos_iff.mpr hx) (Real.cosh_pos _)
    have hd : 0 < 1 - Real.tanh x ^ 2 := sub_pos.mpr (Real.tanh_sq_lt_one x)
    rw [(GenX.hasDerivAt_tanh x).deriv, (GenX.hasDerivAt_tanh (-x)).deriv, Real.tanh_neg, neg_sq]
    exact (mul_neg_of_neg_of_pos (neg_lt_zero.mpr ht) hd).trans (mul_pos ht hd)
  · change ∀ᶠ σ in 𝓝[>] (0 : ℝ), ∀ x : ℝ, 0 < x → _
    filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with σ hσ
    have hσ' : 0 < σ := hσ
    intro x hx
    let t := Real.sqrt 2 * x / σ
    let A := σ * Real.exp (-(x / σ) ^ 2) / (2 * Real.sqrt Real.pi)
    have ht : 0 < t := div_pos (mul_pos (by positivity) hx) hσ'
    have hA : 0 < A := div_pos (mul_pos hσ' (Real.exp_pos _))
      (mul_pos (by norm_num) (Real.sqrt_pos.mpr Real.pi_pos))
    have hF : Ops.normCdf (-t) < Ops.normCdf t :=
      Gelu.strictMono_normCdf ((neg_lt_zero.mpr ht).trans ht)
    rw [(hasDerivAt_sigmaGelu hσ' x).deriv, (hasDerivAt_sigmaGelu hσ' (-x)).deriv]
    simp only [sigmaGelu, geluSlope, mul_neg, neg_div, neg_sq]
    change ((-x) * Ops.normCdf (-t) + A) * Ops.normCdf (-t) <
      (x * Ops.normCdf t + A) * Ops.normCdf t
    nlinarith only [mul_pos hA (sub_pos.mpr hF), mul_nonneg hx.le (sq_nonneg (Ops.normCdf (-t))),
      mul_pos hx (sq_pos_of_ne_zero (Gelu.normCdf_pos t).ne')]

/-- The Gaussian radial cross moment, averaged over the two signs of the preactivation. -/
private def lagRadial (φ : ℝ → ℝ) (v : ℝ) : ℝ :=
  let J := fun x : ℝ => x * (φ x * deriv φ x)
  Limits.gaussAvg (fun x => (J x + J (-x)) / 2) v.toNNReal

/-- A positive reflected pairing on the positive half-line has positive Gaussian mean. -/
private theorem lag_radial_pos {φ : ℝ → ℝ} (hφ : Smooth φ)
    (href : ∀ x : ℝ, 0 < x → φ (-x) * deriv φ (-x) < φ x * deriv φ x)
    {v : ℝ} (hv : 0 < v) : 0 < lagRadial φ v := by
  let J := fun x : ℝ => x * (φ x * deriv φ x)
  let E := fun x : ℝ => (J x + J (-x)) / 2
  obtain ⟨_, _, hf⟩ := hφ.2 φ (by simp)
  obtain ⟨_, _, hd⟩ := hφ.2 (deriv φ) (by simp)
  have hJc : Continuous J := continuous_id.mul (hφ.1.continuous.mul
    (hd.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)))
  have hg := CLT.pseudoLipschitz_scalar_growth (ψ := J)
    (Programs.PseudoLipschitz.mul' (Programs.pseudoLipschitz_coord (0 : Fin 1)) (Programs.PseudoLipschitz.mul' hf hd))
  have hJ : Integrable J (gaussianReal 0 v.toNNReal) :=
    Limits.integrable_of_growth hJc.measurable hg _
  have hJn : Integrable (fun x => J (-x)) (gaussianReal 0 v.toNNReal) :=
    Limits.integrable_of_growth (hJc.comp continuous_neg).measurable
      (fun x => by simpa only [Function.comp_apply, abs_neg] using hg (-x)) _
  have hEc : Continuous E := (hJc.add (hJc.comp continuous_neg)).div_const 2
  have hEi : Integrable E (gaussianReal 0 v.toNNReal) := (hJ.add hJn).div_const 2
  have hpos (x : ℝ) (hx : 0 < x) : 0 < E x := by
    have h := mul_pos hx (sub_pos.mpr (href x hx))
    dsimp only [E, J]
    linarith only [show 0 < x * (φ x * deriv φ x) + (-x) * (φ (-x) * deriv φ (-x)) by
      linarith only [h, show x * (φ x * deriv φ x - φ (-x) * deriv φ (-x)) =
        x * (φ x * deriv φ x) + (-x) * (φ (-x) * deriv φ (-x)) by ring]]
  have hnn (x : ℝ) : 0 ≤ E x := by
    rcases lt_trichotomy x 0 with hx | rfl | hx
    · have he : E (-x) = E x := by simp only [E, neg_neg, add_comm]
      simpa only [he] using (hpos (-x) (neg_pos.mpr hx)).le
    · simp [E, J]
    · exact (hpos x hx).le
  have hopen : IsOpen (Function.support E) := isOpen_ne_fun hEc continuous_const
  have hvol : 0 < volume (Function.support E) := hopen.measure_pos volume ⟨1, (hpos 1 zero_lt_one).ne'⟩
  change 0 < ∫ x, E x ∂gaussianReal 0 v.toNNReal
  exact (integral_pos_iff_support_of_nonneg hnn hEi).2 (pos_iff_ne_zero.2 fun h =>
    hvol.ne' (gaussianReal_absolutelyContinuous' 0 (Real.toNNReal_pos.mpr hv).ne' h))

/-- Propagate both terminal adjoints through the reused transposes down to block i. -/
private def lagCrossGram (V R A S : Layer k → ℝ) (i j : Layer k) (radial terminal : ℝ) : ℝ :=
  let frozen (u : Layer k) := ∏ t ∈ Finset.Ioi u, R t / V t
  let observed (u : Layer k) := radial / V j * ∏ t ∈ Finset.Ioo u j, R t / V t
  let gates (u w : Layer k) := ∏ t ∈ Finset.Ico u w, A t
  gates i j * frozen j * terminal +
    ∑ u ∈ Finset.Ico i j, gates i u * frozen u * observed u * S u

/-- The terminal pairing stays positive under the two-adjoint regression recursion. -/
private theorem lag_crossGram_pos {V R A S : Layer k → ℝ} {radial terminal : ℝ}
    (hV : ∀ i, 0 < V i) (hR : ∀ i, 0 < R i) (hA : ∀ i, 0 < A i) (hS : ∀ i, 0 < S i)
    (hr : 0 < radial) (ht : 0 < terminal) (i j : Layer k) :
    0 < lagCrossGram V R A S i j radial terminal := by
  have ratios (s : Finset (Layer k)) : 0 < ∏ l ∈ s, R l / V l :=
    Finset.prod_pos fun l _ => div_pos (hR l) (hV l)
  have gates (s : Finset (Layer k)) : 0 < ∏ l ∈ s, A l := Finset.prod_pos fun l _ => hA l
  unfold lagCrossGram
  exact add_pos_of_pos_of_nonneg (mul_pos (mul_pos (gates _) (ratios _)) ht)
    (Finset.sum_nonneg fun u _ => (mul_pos (mul_pos (mul_pos (gates _) (ratios _))
      (mul_pos (div_pos hr (hV j)) (ratios _))) (hS u)).le)

/-- Each live block contributes its input energy times the mixed adjoint Gram. -/
private def lagCoefficient (p : AbcParam (k + 1)) (test : LagTest k) (V R A S : Layer k → ℝ) : ℝ :=
  let j := test.layer
  let radial := match test with
    | .diagonal _ .pre => V j
    | _ => R j
  let terminal := match test with
    | .diagonal _ .pre => R j
    | _ => S j
  let factor : ℝ := match test with
    | .overlap => 1
    | .diagonal _ _ => 2
  factor * ∑ i ∈ Finset.univ.filter (fun i => i ≤ j ∧ p.layerR i = 0),
    V i * lagCrossGram V R A S i j radial terminal

/-- A zero prefix minimum is attained by a block contributing strictly positive mass. -/
private theorem lag_coefficient_pos (p : AbcParam (k + 1)) (test : LagTest k)
    (hl : prefixRate p test.layer = 0) {V R A S : Layer k → ℝ}
    (hV : ∀ i, 0 < V i) (hR : ∀ i, 0 < R i) (hA : ∀ i, 0 < A i) (hS : ∀ i, 0 < S i) :
    0 < lagCoefficient p test V R A S := by
  have hne : (Finset.univ.filter (· ≤ test.layer)).Nonempty := ⟨test.layer, by simp⟩
  obtain ⟨i, hi, hmin⟩ := Finset.exists_mem_eq_inf' hne p.layerR
  have hi₀ : p.layerR i = 0 := hmin.symm.trans hl
  have hi' : i ∈ Finset.univ.filter (fun i => i ≤ test.layer ∧ p.layerR i = 0) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, (Finset.mem_filter.mp hi).2, hi₀⟩
  have hsum (r e : ℝ) (hr : 0 < r) (he : 0 < e) :
      0 < ∑ l ∈ Finset.univ.filter (fun l => l ≤ test.layer ∧ p.layerR l = 0),
        V l * lagCrossGram V R A S l test.layer r e := by
    have hterm (l : Layer k) := mul_pos (hV l) (lag_crossGram_pos hV hR hA hS hr he l test.layer)
    exact Finset.sum_pos' (fun l _ => (hterm l).le) ⟨i, hi', hterm i⟩
  cases test with
  | overlap => exact mul_pos zero_lt_one (hsum _ _ (hR _) (hS _))
  | diagonal l kind =>
    cases kind with
    | pre => exact mul_pos zero_lt_two (hsum _ _ (hV _) (hR _))
    | post => exact mul_pos zero_lt_two (hsum _ _ (hR _) (hS _))

open private derivativeMean derivativeMean_change weights_h_succ from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- Pull a test through the activation along the segment between the two preactivations. -/
private def lagPull {n : ℕ} (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (l : Layer k) (b : Fin n → ℝ) (i : Fin n) : ℝ :=
  b i * derivativeMean φ (v.h φ ξ l i) (w.h φ ξ l i)

/-- The divided difference gives an exact adjoint identity at both coincident and distinct rows. -/
private theorem lag_pull_gram {n : ℕ} (v w : Weights k d n) {φ : ℝ → ℝ} (hφ : Smooth φ)
    (ξ : Input d) (l : Layer k) (b : Fin n → ℝ) :
    Training.gram b (w.x φ ξ l - v.x φ ξ l) =
      Training.gram (lagPull v w φ ξ l b) (w.h φ ξ l - v.h φ ξ l) := by
  unfold Training.gram
  apply congrArg (fun s : ℝ => s / n)
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.sub_apply, Weights.x, lagPull, derivativeMean_change hφ]
  ring

/-- Each source acts on the trained input, while the initial transpose transports the test. -/
private theorem lag_hidden_pair {n : ℕ} (v w : Weights k d n) {φ : ℝ → ℝ} (hφ : Smooth φ)
    (ξ : Input d) (l : Fin k) (b : Fin n → ℝ) :
    Training.gram b (w.h φ ξ l.succ - v.h φ ξ l.succ) =
      Training.gram b (hiddenUpdate v w φ ξ l.succ) +
      Training.gram (lagPull v w φ ξ l.castSucc (Ops.linearT 1 (v.hidden l) b))
        (w.h φ ξ l.castSucc - v.h φ ξ l.castSucc) := by
  let dx := w.x φ ξ l.castSucc - v.x φ ξ l.castSucc
  have hrow : w.h φ ξ l.succ - v.h φ ξ l.succ =
      hiddenUpdate v w φ ξ l.succ + Ops.linear 1 (v.hidden l) dx := by
    funext i
    simp only [weights_h_succ, hiddenUpdate, Fin.cases_succ, Pi.sub_apply, Pi.add_apply, dx,
      Ops.linear_apply, mul_one, sub_mul, mul_sub, Finset.sum_sub_distrib]
    ring
  rw [hrow, ← lag_pull_gram v w hφ]
  unfold Training.gram
  simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib, add_div]
  rw [linear_adjoint 1 (v.hidden l) b dx]

/-- Separate the contribution from each weight block to a preactivation test at layer j. -/
private def lagBlockPair {n : ℕ} (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (j : Layer k) : (Fin n → ℝ) → Layer k → ℝ :=
  Fin.induction (motive := fun _ => (Fin n → ℝ) → Layer k → ℝ)
    (fun b i => if i = 0 then Training.gram b (hiddenUpdate v w φ ξ 0) else 0)
    (fun l prev b i =>
      (if i = l.succ then Training.gram b (hiddenUpdate v w φ ξ l.succ) else 0) +
      prev (lagPull v w φ ξ l.castSucc (Ops.linearT 1 (v.hidden l) b)) i) j

/-- At the input there is no incoming feature displacement. -/
private theorem lag_input_change {n : ℕ} (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) :
    w.h φ ξ 0 - v.h φ ξ 0 = hiddenUpdate v w φ ξ 0 := by
  funext i
  simp only [Weights.h, Fin.induction_zero, hiddenUpdate, Fin.cases_zero, Training.hid,
    Ops.linear_apply, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib] <;> ring

/-- The finite sum of block pairings is the full preactivation change on the same draw. -/
private theorem lag_block_sum {n : ℕ} (v w : Weights k d n) {φ : ℝ → ℝ} (hφ : Smooth φ)
    (ξ : Input d) (j : Layer k) (b : Fin n → ℝ) :
    Training.gram b (w.h φ ξ j - v.h φ ξ j) = ∑ i, lagBlockPair v w φ ξ j b i := by
  induction j using Fin.induction generalizing b with
  | zero =>
    rw [lag_input_change]
    simp [lagBlockPair]
  | succ l ih =>
    rw [lag_hidden_pair v w hφ ξ l b, ih]
    simp [lagBlockPair, Finset.sum_add_distrib]

/-- A block above the tested layer makes no contribution at any width or probe rate. -/
private theorem lag_block_above {n : ℕ} (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (j i : Layer k) (hji : j < i) (b : Fin n → ℝ) : lagBlockPair v w φ ξ j b i = 0 := by
  induction j using Fin.induction generalizing b with
  | zero => simp [lagBlockPair, hji.ne']
  | succ l ih =>
    have hprev : l.castSucc < i := (show l.castSucc < l.succ from Nat.lt_succ_self _).trans hji
    simp only [lagBlockPair, Fin.induction_succ, if_neg hji.ne', zero_add]
    apply ih <;> assumption

/-- The terminal test for a diagonal uses the sum of the two rows, and the overlap uses the frozen row. -/
private def lagSeed {n : ℕ} (v w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) :
    LagTest k → Fin n → ℝ
  | .diagonal l .pre => w.h φ ξ l + v.h φ ξ l
  | .diagonal l .post => lagPull v w φ ξ l (w.x φ ξ l + v.x φ ξ l)
  | .overlap => lagPull v w φ ξ (Fin.last k) (v.x φ ξ (Fin.last k))

/-- Evaluate the block pairing on the two executed states of the lag probe. -/
private def lagBlockChange (N : Network k d) (ξ : Input d) (a : ℝ) (test : LagTest k)
    (i : Layer k) : Statistic k d := fun _ z =>
  let v := initWeights N.param z
  let w := state N (probe ξ a) 2 z
  lagBlockPair v w N.act ξ test.layer (lagSeed v w N.act ξ test) i

/-- Polarize the executed observable before transporting its test to earlier layers. -/
private theorem lag_change_seed (N : Network k d) (hφ : Smooth N.act) (ξ : Input d)
    (a : ℝ) (test : LagTest k) {n : ℕ} (z : Draw k d n) :
    let v := initWeights N.param z
    let w := state N (probe ξ a) 2 z
    lagChange N ξ a test 2 n z = Training.gram (lagSeed v w N.act ξ test)
      (w.h N.act ξ test.layer - v.h N.act ξ test.layer) := by
  intro v w
  have hdiag (x y : Fin n → ℝ) :
      Training.gram x x - Training.gram y y = Training.gram (x + y) (x - y) := by
    unfold Training.gram
    rw [← sub_div, ← Finset.sum_sub_distrib]
    apply congrArg (fun s : ℝ => s / n)
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Pi.sub_apply, Pi.add_apply]
    ring
  cases test with
  | overlap => exact lag_pull_gram v w hφ ξ _ _
  | diagonal l kind =>
    cases kind with
    | pre => exact hdiag _ _
    | post => exact (hdiag _ _).trans (lag_pull_gram v w hφ ξ l _)

/-- The secant adjoints decompose all three executed step-two tests exactly. -/
private theorem lag_change_sum (N : Network k d) (hφ : Smooth N.act) (ξ : Input d)
    (a : ℝ) (test : LagTest k) {n : ℕ} (z : Draw k d n) :
    lagChange N ξ a test 2 n z = ∑ i, lagBlockChange N ξ a test i n z :=
  (lag_change_seed N hφ ξ a test z).trans (lag_block_sum _ _ hφ _ _ _)

open private encoded_register encoded_mul encoded_const encoded_gram_rows encoded_derivativeMean
  encoded_hidden_transpose transpose_step_apply atLimit_unscale widthScale_ne
  from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- Pairing against an encoded test retains the width power of the individual weight block. -/
private theorem lag_source_limit (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) (a : ℝ) (l : Layer k)
    (b : Rows k d) (hb : EncodedRows N b) :
    ∃ c, AtLimit (fun n z => Training.gram (b n z) (hiddenUpdate (initWeights N.param z)
      (state N (probe ξ a) 2 z) N.act ξ l)) (if N.param.layerR l = 0 then c else 0) := by
  let u := probe ξ a
  let w (t : ℕ) {n : ℕ} (z : Draw k d n) := state N u t z
  have enc (t : ℕ) := encode_stage N hφ hp u t
  have he (i : Layer k) : 0 ≤ N.param.layerR i := hp.2.1.trans (Finset.inf'_le _ (Finset.mem_univ i))
  cases l using Fin.cases with
  | zero =>
    have hr : prefixRate N.param 0 = N.param.layerR 0 := by
      unfold prefixRate
      refine le_antisymm (Finset.inf'_le N.param.layerR
        (show (0 : Layer k) ∈ Finset.univ.filter (· ≤ (0 : Layer k)) by simp)) ?_
      apply (Finset.le_inf'_iff _ _).2
      intro i hi
      exact (congrArg N.param.layerR (le_antisymm (Fin.zero_le i) (Finset.mem_filter.mp hi).2)).le
    have hδ := (enc 2).1.changeRow .pre 0 ξ
    rw [hr] at hδ
    obtain ⟨c, hc⟩ := represented_limit N hφ hp.1 hs _ (encode_row_gram N _ _ hb hδ)
    refine ⟨c, atLimit_unscale (he 0) ?_⟩
    filter_upwards [hc] with z hz
    apply hz.congr
    intro n
    rw [normalized, ← lag_input_change]
    simp only [change, vector, Training.gram, ← mul_div_assoc, ← Finset.sum_div] <;> ring
  | succ j =>
    let e := N.param.layerR j.succ
    let m := min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))
    let X (t : ℕ) : Rows k d := fun _ z => (w t z).x N.act ξ j.castSucc
    let B (t : ℕ) : Rows k d := fun n z i => (w t z).back N.act ξ j.succ i / widthScale n m
    let Y (t : ℕ) : Rows k d := fun n z i => (-a * X t n z i) * Training.gram (B t n z) (b n z)
    have eX (t : ℕ) : EncodedRows N (X t) := (enc t).1.feature j.castSucc ξ
    have eY (t : ℕ) : EncodedRows N (Y t) :=
      encoded_mul N (encoded_mul N (encoded_const N (-a)) (eX t))
        (encoded_gram_rows N ((enc t).2 j.succ ξ) hb)
    obtain ⟨c, hc⟩ := represented_limit N hφ hp.1 hs _
      (encode_row_gram N _ _ (encoded_add N (eY 0) (eY 1)) (eX 2))
    refine ⟨c, atLimit_unscale (he j.succ) ?_⟩
    filter_upwards [hc] with z hz
    apply hz.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    let T (t : ℕ) := Ops.linearT 1 ((w t (z n)).hidden j) (b n (z n))
    have hexp : N.param.stepCost j.succ.castSucc + m - 1 = e := by
      simp [e, m, AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator] <;> ring
    have hstep (t : ℕ) (i : Fin n) :
        T (t + 1) i = T t i + widthScale n e * Y t n (z n) i := by
      have h := transpose_step_apply hn N.param (w t (z n)) N.act u t j (b n (z n)) i m
      simp only [u, probe, deriv_id, mul_one, hexp] at h
      refine h.trans ?_
      dsimp only [T, Y, X, B]
      ring
    have hdiff (i : Fin n) : Ops.linearT 1 ((w 2 (z n)).hidden j - (w 0 (z n)).hidden j)
        (b n (z n)) i = widthScale n e * (Y 0 n (z n) i + Y 1 n (z n) i) := by
      calc
        _ = T 2 i - T 0 i := by simp [T, Ops.linearT_apply, mul_sub, sub_mul, Finset.sum_sub_distrib]
        _ = _ := by
          rw [hstep 1, hstep 0]
          ring
    change Training.gram (fun i => Y 0 n (z n) i + Y 1 n (z n) i) (X 2 n (z n)) =
      Training.gram (b n (z n)) (Ops.linear 1 ((w 2 (z n)).hidden j - (w 0 (z n)).hidden j)
        (X 2 n (z n))) / widthScale n e
    apply (eq_div_iff (widthScale_ne hn e)).2
    unfold Training.gram
    rw [linear_adjoint, div_mul_eq_mul_div, Finset.sum_mul]
    apply congrArg (fun x : ℝ => x / n)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hdiff]
    ring

/-- At a fixed probe rate each block contraction has a deterministic limit on the original draws. -/
private theorem lag_block_limits (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) (a : ℝ) (test : LagTest k) :
    ∀ i, ∃ c, AtLimit (lagBlockChange N ξ a test i) (if N.param.layerR i = 0 then c else 0) := by
  let u := probe ξ a
  let v {n : ℕ} (z : Draw k d n) := initWeights N.param z
  let w {n : ℕ} (z : Draw k d n) := state N u 2 z
  let old (l : Layer k) : Rows k d := fun _ z => (v z).h N.act ξ l
  let newH (l : Layer k) : Rows k d := fun _ z => (w z).h N.act ξ l
  let δ (l : Layer k) : Rows k d := fun n z => newH l n z - old l n z
  have hf := (encode_stage N hφ hp u 2).1
  have eold (l : Layer k) : EncodedRows N (old l) := encode_initial_vector N hφ hp.1 .pre l ξ
  have eδ (l : Layer k) : EncodedRows N (δ l) := by
    let r := prefixRate N.param l
    have hr : 0 ≤ r := (Finset.le_inf'_iff _ _).2 fun i _ =>
      hp.2.1.trans (Finset.inf'_le _ (Finset.mem_univ i))
    apply encoded_congr N (encoded_mul N (hf.changeRow .pre l ξ) (encoded_register N (.scale r hr)))
    exact fun n hn z i => div_mul_cancel₀ _ (widthScale_ne hn r)
  have enew (l : Layer k) : EncodedRows N (newH l) := by
    apply encoded_congr N (encoded_add N (eold l) (eδ l))
    intro n _ z i
    change old l n z i + (newH l n z i - old l n z i) = newH l n z i
    ring
  have epull (l : Layer k) {b : Rows k d} (hb : EncodedRows N b) :
      EncodedRows N (fun n z => lagPull (v z) (w z) N.act ξ l (b n z)) :=
    encoded_mul N hb (encoded_derivativeMean N hφ (eold l) (enew l))
  have hpair (l : Layer k) (b : Rows k d) (hb : EncodedRows N b) (i : Layer k) :
      ∃ c, AtLimit (fun n z => lagBlockPair (v z) (w z) N.act ξ l (b n z) i)
        (if N.param.layerR i = 0 then c else 0) := by
    induction l using Fin.induction generalizing b with
    | zero =>
      by_cases hi : i = 0
      · subst i
        simpa [lagBlockPair] using lag_source_limit N hφ hp hs ξ a 0 b hb
      · exact ⟨0, ae_of_all _ fun z => by simpa [lagBlockPair, hi] using
          (tendsto_const_nhds : Tendsto (fun _ : ℕ => (0 : ℝ)) atTop (𝓝 0))⟩
    | succ j ih =>
      let back : Rows k d := fun n z =>
        lagPull (v z) (w z) N.act ξ j.castSucc (Ops.linearT 1 ((v z).hidden j) (b n z))
      have eb : EncodedRows N back :=
        epull j.castSucc (encoded_hidden_transpose N hp u j hb 0 (fun t ht => (Nat.not_lt_zero t ht).elim))
      by_cases hi : i = j.succ
      · subst i
        obtain ⟨c, hc⟩ := lag_source_limit N hφ hp hs ξ a j.succ b hb
        refine ⟨c, hc.mono fun z hz => hz.congr fun n => ?_⟩
        change Training.gram _ _ = (if j.succ = j.succ then _ else 0) +
          lagBlockPair (v (z n)) (w (z n)) N.act ξ j.castSucc (back n (z n)) j.succ
        rw [if_pos rfl, lag_block_above _ _ _ _ _ _ (show j.castSucc < j.succ from Nat.lt_succ_self _) _, add_zero]
      · obtain ⟨c, hc⟩ := ih back eb
        refine ⟨c, hc.mono fun z hz => hz.congr fun n => ?_⟩
        simp only [lagBlockPair, Fin.induction_succ, if_neg hi, zero_add, back]
  have eseed : EncodedRows N (fun _ z => lagSeed (v z) (w z) N.act ξ test) := by
    cases test with
    | overlap => exact epull _ (encode_initial_vector N hφ hp.1 .post _ ξ)
    | diagonal l kind =>
      cases kind with
      | pre => exact encoded_add N (enew l) (eold l)
      | post => exact epull l (encoded_add N (hf.feature l ξ) (encode_initial_vector N hφ hp.1 .post l ξ))
  exact hpair test.layer _ eseed

/-- Summing blockwise rate limits only requires a common draw at each fixed positive rate. -/
private theorem lag_sum_variations (N : Network k d) (hφ : Smooth N.act) (ξ : Input d)
    (test : LagTest k) (F : ℝ → ℝ) (hF : ∀ a, AtLimit (lagChange N ξ a test 2) (F a))
    (G : Layer k → ℝ → ℝ) (hG : ∀ i a, AtLimit (lagBlockChange N ξ a test i) (G i a))
    (D : Layer k → ℝ)
    (hD : ∀ i, Tendsto (fun a => G i a / a ^ 2) (𝓝[>] 0) (𝓝 (D i))) :
    Tendsto (fun a => F a / a ^ 2) (𝓝[>] 0) (𝓝 (∑ i, D i)) := by
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  have he (a : ℝ) : F a = ∑ i, G i a := by
    have hb : ∀ᵐ z ∂widthLaw k d, ∀ i, Tendsto
        (fun n => lagBlockChange N ξ a test i n (z n)) atTop (𝓝 (G i a)) :=
      ae_all_iff.2 (fun i => hG i a)
    obtain ⟨z, hf, hz⟩ := (Eventually.and (hF a) hb).exists
    apply tendsto_nhds_unique hf
    exact (tendsto_finsetSum Finset.univ fun i _ => hz i).congr
      fun n => (lag_change_sum N hφ ξ a test (z n)).symm
  apply (tendsto_finsetSum Finset.univ fun i _ => hD i).congr
  intro a
  rw [he a, Finset.sum_div]

/-- Propagate a preactivation seed through the initial transposes, starting at its own layer. -/
private def lagFrozenBack {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (j : Layer k) (seed : Fin n → ℝ) (l : Layer k) : Fin n → ℝ :=
  Fin.reverseInduction (motive := fun _ => Fin n → ℝ) (if j = Fin.last k then seed else 0)
    (fun t next => if j = t.castSucc then seed else fun i =>
      Ops.linearT 1 (w.hidden t) next i * deriv φ (w.h φ ξ t.castSucc i)) l

/-- The preactivation gradient of a frozen overlap or half diagonal at initialization. -/
private def lagFrozenSeed {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (test : LagTest k) (i : Fin n) : ℝ :=
  match test with
  | .diagonal l .pre => w.h φ ξ l i
  | _ => w.x φ ξ test.layer i * deriv φ (w.h φ ξ test.layer i)

open private encoded_map from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- Both frozen adjoints use the same initial matrices and have a joint Gram limit at each layer. -/
private theorem lag_frozen_pair_limits (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) (test : LagTest k) :
    let B (t : LagTest k) (l : Layer k) : Rows k d := fun _ z =>
      let w := initWeights N.param z
      lagFrozenBack w N.act ξ t.layer (lagFrozenSeed w N.act ξ t) l
    ∃ M : Layer k → ℝ, ∀ l, AtLimit (fun n z => Training.gram (B .overlap l n z) (B test l n z)) (M l) := by
  intro B
  let w {n : ℕ} (z : Draw k d n) := initWeights N.param z
  have hd (l : Layer k) : EncodedRows N (fun _ z i => deriv N.act ((w z).h N.act ξ l i)) :=
    encoded_map N (encode_initial_vector N hφ hp.1 .pre l ξ) (deriv N.act) (hφ.2 _ (by simp))
  have hpost (l : Layer k) := encoded_mul N (encode_initial_vector N hφ hp.1 .post l ξ) (hd l)
  have eB (t : LagTest k) (l : Layer k) : EncodedRows N (B t l) := by
    let y : Rows k d := fun _ z => lagFrozenSeed (w z) N.act ξ t
    have hy : EncodedRows N y := by
      cases t with
      | overlap => exact hpost _
      | diagonal j kind =>
        cases kind with
        | pre => exact encode_initial_vector N hφ hp.1 .pre j ξ
        | post => exact hpost j
    induction l using Fin.reverseInduction with
    | last =>
      by_cases hj : t.layer = Fin.last k
      · simpa only [B, lagFrozenBack, Fin.reverseInduction_last, if_pos hj, y, w] using hy
      · refine encoded_congr N (encoded_const N 0) fun n _ z i => ?_
        simp [B, lagFrozenBack, hj]
    | cast j ih =>
      by_cases hj : t.layer = j.castSucc
      · simpa only [B, lagFrozenBack, Fin.reverseInduction_castSucc, if_pos hj, y, w] using hy
      · have ht := encoded_hidden_transpose N hp (probe ξ 0) j ih 0 (fun s h => (Nat.not_lt_zero s h).elim)
        simp only [B, lagFrozenBack, Fin.reverseInduction_castSucc, if_neg hj, w]
        exact encoded_mul N ht (hd j.castSucc)
  choose M hM using fun l => represented_limit N hφ hp.1 hs _
    (encode_row_gram N _ _ (eB .overlap l) (eB test l))
  exact ⟨M, hM⟩

/-- Unroll the mixed Gram recursion from its terminal seed, keeping the radial shift at each transpose. -/
private theorem lag_crossGram_of_regression (V R A S M : Layer k → ℝ) (j : Layer k) (radial terminal : ℝ)
    (hterminal : M j = (∏ t ∈ Finset.Ioi j, R t / V t) * terminal)
    (hstep : ∀ l : Fin k, l.castSucc < j →
      M l.castSucc = A l.castSucc * M l.succ +
        (∏ t ∈ Finset.Ioi l.castSucc, R t / V t) *
          (radial / V j * ∏ t ∈ Finset.Ioo l.castSucc j, R t / V t) * S l.castSucc)
    (i : Layer k) (hij : i ≤ j) : M i = lagCrossGram V R A S i j radial terminal := by
  let P (u w : Layer k) := ∏ t ∈ Finset.Ico u w, A t
  let E := (∏ t ∈ Finset.Ioi j, R t / V t) * terminal
  let U (u : Layer k) := (∏ t ∈ Finset.Ioi u, R t / V t) *
    (radial / V j * ∏ t ∈ Finset.Ioo u j, R t / V t) * S u
  have closed (u : Layer k) : lagCrossGram V R A S u j radial terminal =
      P u j * E + ∑ t ∈ Finset.Ico u j, P u t * U t := by
    simp only [lagCrossGram, P, E, U, mul_assoc]
  have hatj : M j = lagCrossGram V R A S j j radial terminal := by
    rw [closed, hterminal]
    simp [P, E]
  have splitIco (l : Fin k) (u : Layer k) (hu : l.castSucc < u) :
      Finset.Ico l.castSucc u = insert l.castSucc (Finset.Ico l.succ u) := by
    ext v
    simp only [Finset.mem_Ico, Finset.mem_insert, Fin.ext_iff]
    change (l.val ≤ v.val ∧ v.val < u.val) ↔ v.val = l.val ∨ (l.val + 1 ≤ v.val ∧ v.val < u.val)
    change l.val < u.val at hu
    omega
  have outside (l : Fin k) (u : Layer k) : l.castSucc ∉ Finset.Ico l.succ u :=
    fun h => (Nat.not_succ_le_self l.val) (Finset.mem_Ico.mp h).1
  have hprod (l : Fin k) (u : Layer k) (hu : l.castSucc < u) :
      P l.castSucc u = A l.castSucc * P l.succ u := by
    simp only [P, splitIco l u hu, Finset.prod_insert (outside l u)]
  induction i using Fin.reverseInduction with
  | last =>
    have h : Fin.last k = j := le_antisymm hij (Fin.le_last _)
    rw [h]
    exact hatj
  | cast l ih =>
    rcases hij.eq_or_lt with hj | hj
    · rw [hj]
      exact hatj
    have hnext : l.succ ≤ j := Nat.succ_le_of_lt hj
    have hsum : (∑ t ∈ Finset.Ico l.castSucc j, P l.castSucc t * U t) =
        U l.castSucc + A l.castSucc * ∑ t ∈ Finset.Ico l.succ j, P l.succ t * U t := by
      rw [splitIco l j hj, Finset.sum_insert (outside l j), Finset.mul_sum]
      rw [show P l.castSucc l.castSucc = 1 by simp [P], one_mul]
      congr 1
      refine Finset.sum_congr rfl fun t ht => ?_
      have hlt : l.castSucc < t := (Finset.mem_Ico.mp ht).1
      rw [hprod l t hlt, mul_assoc]
    calc M l.castSucc = A l.castSucc * M l.succ + U l.castSucc := hstep l hj
      _ = _ := by
        rw [ih hnext, closed l.succ, closed l.castSucc, hprod l j hj, hsum]
        ring

open private joint_reindex widthLaw_gaussianDraws derivativeMean_pl widthScale_factor widthScale_add
  from TensorEngine.Proofs.TP4Class.Analytic.Program
open private first_comp_pl PaperMap from TensorEngine.Proofs.TP4Class.Analytic.FirstStep

open NoRank.Initial in
/-- A scalar-parameter test of the initial Gaussian rows has a continuous population mean. -/
private theorem lag_initial_row_family {r : ℕ}
    (f : (Fin r → ℝ) → (Fin (d + 1) → ℝ) → ℝ) (hf : Joint f) :
    Continuous (fun c => ∫ x, f c x ∂stdPi (d + 1)) ∧
    ∀ (θ : ℕ → Fin r → ℝ) (c : Fin r → ℝ), Tendsto θ atTop (𝓝 c) →
      AtLimit (k := 0) (d := d) (fun n z => (∑ i, f (θ n) (z.1 i)) / n) (∫ x, f c x ∂stdPi (d + 1)) := by
  let P : Program 0 (d + 1) r := ⟨fun _ => none, fun _ => false, fun _ => 1,
    fun _ _ _ => 0, fun _ _ _ => 0⟩
  let o : Readout r (d + 1) 0 :=
    .test (fun c x => f (c ∘ Fin.castAdd 1) (x ∘ Fin.castAdd 0))
  have ho : o.Regular := joint_reindex hf _ _
  have hi : ∀ j < 0, Joint (P.input j) := fun j hj => (Nat.not_lt_zero j hj).elim
  have hψ : ∀ j ≤ 0, Joint (P.ψ j) := fun _ _ => (GenX.plx_const 0).pl
  have hleft {m s : ℕ} (x : Fin m → ℝ) (y : Fin s → ℝ) :
      Fin.append x y ∘ Fin.castAdd s = x := funext (Fin.append_left x y)
  have hlim (c : Fin r → ℝ) : P.limit 0 1 o c = ∫ x, f c x ∂stdPi (d + 1) := by
    have hrow (x : Fin (d + 1) → ℝ) : P.limitRow 0 1 0 c x ∘ Fin.castAdd 0 = x := by
      funext j
      change IV.zV _ _ _ _ _ _ _ 0 x (Fin.castAdd 0 j) = _
      rw [IV.zV_init]
      simp [CFC.sqrt_one, Matrix.one_apply]
    simp only [o, Program.limit, hleft, hrow]
  constructor
  · have hc := (iv_readout_uniform P 0 1 hi hψ o ho).1
    rwa [show P.limit 0 1 o = _ from funext hlim] at hc
  · intro θ c hθ
    letI : IsProbabilityMeasure (widthLaw 0 d) := by
      unfold widthLaw
      infer_instance
    have h := master_initial_ae P 0 1 hi (fun j hj => Or.inl (hψ j hj)) (widthLaw 0 d)
      (fun n z => z n) (widthLaw_gaussianDraws 0 d) (fun n _ => θ n) c
      (ae_of_all _ fun _ => hθ) o ho
    simpa only [hlim, o, Program.eval, hleft, AtLimit] using h

/-- At one live hidden layer the preactivation displacement divided by a² is a row function. -/
private def lagOneDirection (φ : ℝ → ℝ) (Q b e h v : ℝ) : ℝ :=
  let h₁ := h - b * Q * (e * v) * deriv φ h
  Q * ((φ h - e * v) * deriv φ h₁ - e * v * deriv φ h)

/-- The squared-rate quotient extends to b = e = 0 by the activation secant. -/
private def lagOneTest (φ : ℝ → ℝ) (Q : ℝ) (test : LagTest 0) (b e h v : ℝ) : ℝ :=
  let dh := lagOneDirection φ Q b e h v
  let y := h + b * dh
  let seed := match test with
    | .diagonal _ .pre => y + h
    | .diagonal _ .post => (φ y + φ h) * derivativeMean φ h y
    | .overlap => φ h * derivativeMean φ h y
  seed * dh

open NoRank.Initial in
/-- Both width-dependent scalars enter the one-layer row test jointly pseudo-Lipschitzly. -/
private theorem lag_one_joint {φ : ℝ → ℝ} (hφ : Smooth φ) (ξ : Input d) (test : LagTest 0) :
    Joint (fun (c : Fin 2 → ℝ) (r : Fin (d + 1) → ℝ) =>
      lagOneTest φ (Training.gram ξ ξ) test (c 0) (c 1) (Training.hrow ξ r) (Training.vrow r)) := by
  let Q := Training.gram ξ ξ
  let B := fun u : Fin (2 + (d + 1)) → ℝ => u (Fin.castAdd (d + 1) (0 : Fin 2))
  let E := fun u : Fin (2 + (d + 1)) → ℝ => u (Fin.castAdd (d + 1) (1 : Fin 2))
  let H := fun u : Fin (2 + (d + 1)) → ℝ => Training.hrow ξ (u ∘ Fin.natAdd 2)
  let V := fun u : Fin (2 + (d + 1)) → ℝ => u (Fin.natAdd 2 (Fin.last d))
  have hH : GenX.Plx H := (GenX.plx_sum
    (fun (j : Fin d) (u : Fin (2 + (d + 1)) → ℝ) => u (Fin.natAdd 2 j.castSucc) * ξ j)
    (fun j : Fin d => (GenX.plx_coord _).mul (GenX.plx_const (ξ j)))).mul (GenX.plx_const (1 / Real.sqrt d))
  have hB : GenX.Plx B := GenX.plx_coord _
  have hEV : GenX.Plx (fun u => E u * V u) := (GenX.plx_coord _).mul (GenX.plx_coord _)
  have hf := first_comp_pl hφ (g := φ) (by simp) hH
  have hd := first_comp_pl hφ (g := deriv φ) (by simp) hH
  have h₁ := hH.sub (((hB.mul (GenX.plx_const Q)).mul hEV).mul hd)
  let dh := fun u => lagOneDirection φ Q (B u) (E u) (H u) (V u)
  have hdh : GenX.Plx dh := (GenX.plx_const Q).mul
    (((hf.sub hEV).mul (first_comp_pl hφ (g := deriv φ) (by simp) h₁)).sub (hEV.mul hd))
  let Y := fun u => H u + B u * dh u
  have hY : GenX.Plx Y := hH.add (hB.mul hdh)
  obtain ⟨_, _, hD⟩ := (derivativeMean_pl hφ).pl
  have coords (j : Fin 2) : GenX.Plx (fun u => if j = 0 then H u else Y u) := by
    by_cases hj : j = 0
    · simpa only [if_pos hj] using hH
    · simpa only [if_neg hj] using hY
  have hs : GenX.Plx (fun u => derivativeMean φ (H u) (Y u)) := by
    exact LocPL.comp_pl hD (Θ := ℝ) (θ₀ := 0) (F := fun j _ u => if j = 0 then H u else Y u) coords
  cases test with
  | overlap => exact ((hf.mul hs).mul hdh).pl
  | diagonal l kind =>
    cases kind with
    | pre => exact ((hY.add hH).mul hdh).pl
    | post => exact ((((first_comp_pl hφ (g := φ) (by simp) hY).add hf).mul hs).mul hdh).pl

/-- The input contraction in the executed one-layer step uses the normalized input Gram. -/
private theorem lag_one_step_h {n : ℕ} (p : AbcParam 1) (φ : ℝ → ℝ) (ξ : Input d)
    (a : ℝ) (t : ℕ) (w : Weights 0 d n) (i : Fin n) :
    (w.step φ p (probe ξ a) t).h φ ξ 0 i = w.h φ ξ 0 i -
      (a * widthScale n (p.stepCost 0)) * Training.gram ξ ξ * (w.readout i * deriv φ (w.h φ ξ 0 i)) := by
  let m := a * widthScale n (p.stepCost 0)
  have hb (i : Fin n) : w.back φ ξ 0 i = w.readout i * deriv φ (w.h φ ξ 0 i) := by
    change w.back φ ξ (Fin.last 0) i = _
    rw [Weights.back, Fin.reverseInduction_last]
    rfl
  have hin : (w.step φ p (probe ξ a) t).input =
      Training.stepU φ (deriv φ) (fun _ => 1) 1 m w.input w.readout ξ := by
    funext i j
    simp only [Weights.step, probe, deriv_id, hb, Training.stepU, Training.gradU, Training.chi,
      Fin.castSucc_zero, Weights.h, Fin.induction_zero, m, one_mul, mul_one] <;> ring
  change Training.hid (w.step φ p (probe ξ a) t).input ξ i = _
  rw [hin]
  simpa only [Training.hidAfter, Training.chi, mul_one, Weights.h, Fin.induction_zero, m] using
    Training.hidAfter_eq φ (deriv φ) (fun _ => 1) 1 m w.input w.readout ξ ξ i

/-- Two executed steps give the row quotient with e equal to the residual readout scale divided by a. -/
private theorem lag_one_eval (p : AbcParam 1) (hp : p.Pseudostable)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) (hl : p.layerR 0 = 0)
    {φ : ℝ → ℝ} (hφ : Smooth φ) (ξ : Input d) (a : ℝ) (ha : a ≠ 0) (test : LagTest 0)
    {n : ℕ} (hnw : 0 < n) (z : Draw 0 d n) :
    let e := widthScale n (p.initCost (Fin.last _) - p.stepCost (Fin.last _)) / a
    lagChange (model p d φ) ξ a test 2 n z = a ^ 2 *
      ((∑ i, lagOneTest φ (Training.gram ξ ξ) test (a ^ 2) e (Training.hrow ξ (z.1 i)) (Training.vrow (z.1 i))) / n) := by
  intro e
  let s := p.initCost (Fin.last _)
  let q := p.stepCost (Fin.last _)
  let Q := Training.gram ξ ξ
  let H := fun i => Training.hrow ξ (z.1 i)
  let V := fun i => Training.vrow (z.1 i)
  let b := a ^ 2
  let Y := fun i => H i - b * Q * (e * V i) * deriv φ (H i)
  let w := trajectory p φ (probe ξ a) z
  have hinit : p.initCost 0 = 0 := by
    simpa [AbcParam.firstIndicator] using hp.1.1 (0 : Layer 0)
  have hq : p.stepCost 0 + q = 0 := by
    have h := hl
    simp [AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator] at h
    have h2 : min (p.initCost (Fin.last 1)) (p.stepCost (Fin.last 1)) = q := min_eq_right hn.le
    change min (p.initCost (Fin.last 1)) (p.stepCost (Fin.last 1)) + p.stepCost 0 = 0 at h
    rw [h2] at h
    linarith
  have hB : widthScale n (p.stepCost 0) * widthScale n q = 1 := by
    rw [← widthScale_add hnw, hq]
    simp [widthScale]
  have hS : widthScale n (p.stepCost 0) * widthScale n s = a * e := by
    rw [widthScale_factor hnw s q, ← mul_assoc, hB, one_mul]
    dsimp only [e, s, q]
    field_simp [ha] <;> ring
  have h₀ (i : Fin n) : (w 0).h φ ξ 0 i = H i := by
    simp only [w, trajectory, Weights.h, Fin.induction_zero, initWeights, hinit, widthScale,
      neg_zero, Real.rpow_zero, one_mul, H, Training.hid_Ue]
  have h₁ (i : Fin n) : (w 1).h φ ξ 0 i = Y i := by
    change ((w 0).step φ p (probe ξ a) 0).h φ ξ 0 i = _
    rw [lag_one_step_h, h₀]
    change H i - (a * widthScale n (p.stepCost 0)) * Q *
      ((widthScale n s * V i) * deriv φ (H i)) = _
    dsimp only [Y, b]
    linear_combination -a * Q * V i * deriv φ (H i) * hS
  have hread (i : Fin n) : (w 1).readout i = widthScale n s * V i - a * widthScale n q * φ (H i) := by
    change ((w 0).step φ p (probe ξ a) 0).readout i = _
    simp only [Weights.step, probe, deriv_id, mul_one, Weights.x,
      show Fin.last 0 = (0 : Layer 0) from rfl, h₀] <;> rfl
  have h₂ (i : Fin n) : (w 2).h φ ξ 0 i = H i + b * lagOneDirection φ Q b e (H i) (V i) := by
    change ((w 1).step φ p (probe ξ a) 1).h φ ξ 0 i = _
    rw [lag_one_step_h, h₁, hread]
    change Y i - (a * widthScale n (p.stepCost 0)) * Q *
      ((widthScale n s * V i - a * widthScale n q * φ (H i)) * deriv φ (Y i)) =
      H i + b * (Q * ((φ (H i) - e * V i) * deriv φ (Y i) - e * V i * deriv φ (H i)))
    calc
      _ = Y i - a * Q * ((widthScale n (p.stepCost 0) * widthScale n s) * V i -
          a * (widthScale n (p.stepCost 0) * widthScale n q) * φ (H i)) * deriv φ (Y i) := by ring
      _ = _ := by
        rw [hS, hB]
        dsimp only [Y, b]
        ring
  rw [lag_change_seed _ hφ, Training.gram, ← mul_div_assoc, Finset.mul_sum]
  apply congrArg (fun x : ℝ => x / n)
  refine Finset.sum_congr rfl fun i _ => ?_
  have ht (l : Layer 0) : l = 0 := Fin.fin_one_eq_zero _
  change lagSeed (w 0) (w 2) φ ξ test i *
    ((w 2).h φ ξ test.layer i - (w 0).h φ ξ test.layer i) =
    b * lagOneTest φ Q test b e (H i) (V i)
  cases test with
  | overlap =>
    simp only [lagSeed, LagTest.layer, ht (Fin.last 0), lagPull, Weights.x, h₀, h₂, lagOneTest]
    ring
  | diagonal l kind =>
    cases kind <;>
      simp only [lagSeed, LagTest.layer, ht l, Pi.add_apply, lagPull, Weights.x, h₀, h₂, lagOneTest] <;> ring

/-- Gaussian reflection identifies the symmetrized radial test with the original moment. -/
private theorem lag_radial_mean {φ : ℝ → ℝ} (hφ : Smooth φ) (q : ℝ) :
    lagRadial φ q = Limits.gaussAvg (fun x => x * (φ x * deriv φ x)) q.toNNReal := by
  let μ := gaussianReal 0 q.toNNReal
  let J := fun x : ℝ => x * (φ x * deriv φ x)
  obtain ⟨_, _, hf⟩ := hφ.2 φ (by simp)
  obtain ⟨_, _, hd⟩ := hφ.2 (deriv φ) (by simp)
  have hj := Programs.PseudoLipschitz.mul' (Programs.pseudoLipschitz_coord (0 : Fin 1))
    (Programs.PseudoLipschitz.mul' hf hd)
  have hm : Measurable J := (CLT.pseudoLipschitz_scalar_continuous (ψ := J) hj).measurable
  have hI : Integrable J μ :=
    Limits.integrable_of_growth hm (CLT.pseudoLipschitz_scalar_growth (ψ := J) hj) _
  have hneg : MeasurePreserving (fun x : ℝ => -x) μ μ :=
    ⟨measurable_neg, by simp [μ, gaussianReal_map_neg]⟩
  have hJn : Integrable (fun x => J (-x)) μ := (hneg.integrable_comp hm.aestronglyMeasurable).2 hI
  have hmap := integral_map hneg.measurable.aemeasurable (f := J) (μ := μ) hm.aestronglyMeasurable
  rw [hneg.map_eq] at hmap
  change (∫ x, (J x + J (-x)) / 2 ∂μ) = ∫ x, J x ∂μ
  rw [integral_div, integral_add hI hJn, ← hmap]
  ring

/-- At the live one-layer face the endpoint integral is the coefficient of the requested test. -/
private theorem lag_one_center {φ : ℝ → ℝ} (hφ : Smooth φ) (p : AbcParam 1)
    (hl : p.layerR 0 = 0) (ξ : Input d) (test : LagTest 0) :
    let V (i : Layer 0) := featureCov φ i.val ξ ξ
    let R i := lagRadial φ (V i)
    let A i := Limits.gaussAvg (fun x => deriv φ x ^ 2) (V i).toNNReal
    let S i := Limits.gaussAvg (fun x => (φ x * deriv φ x) ^ 2) (V i).toNNReal
    (∫ r, lagOneTest φ (Training.gram ξ ξ) test 0 0 (Training.hrow ξ r) (Training.vrow r)
        ∂stdPi (d + 1)) = lagCoefficient p test V R A S := by
  intro V R A S
  let Q := Training.gram ξ ξ
  let J := fun h : ℝ => h * (φ h * deriv φ h)
  let T := fun h : ℝ => (φ h * deriv φ h) ^ 2
  obtain ⟨_, _, hd⟩ := hφ.2 (deriv φ) (by simp)
  have hdc : Continuous (deriv φ) := hd.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have mp : (stdPi (d + 1)).map (Training.hrow ξ) = gaussianReal 0 Q.toNNReal := by
    change (stdPi (d + 1)).map (Training.hinit ξ ∘ fun r => Fin.init r) = _
    have hm : Measurable (Training.hinit ξ) := by
      unfold Training.hinit
      fun_prop
    rw [← Measure.map_map hm (Programs.measurable_init d), Programs.stdPi_map_init, Training.hinit_map]
  have mean (f : ℝ → ℝ) (hf : Continuous f) :
      (∫ r, f (Training.hrow ξ r) ∂stdPi (d + 1)) = Limits.gaussAvg f Q.toNNReal := by
    rw [Limits.gaussAvg, ← mp, integral_map (Training.measurable_hrow ξ).aemeasurable hf.aestronglyMeasurable]
  have hJ : (∫ r, J (Training.hrow ξ r) ∂stdPi (d + 1)) = R 0 :=
    (mean J (continuous_id.mul (hφ.1.continuous.mul hdc))).trans (lag_radial_mean hφ Q).symm
  have hT : (∫ r, T (Training.hrow ξ r) ∂stdPi (d + 1)) = S 0 :=
    mean T ((hφ.1.continuous.mul hdc).pow 2)
  have hgate (x : ℝ) : derivativeMean φ x x = deriv φ x := by
    simp [derivativeMean, show ∀ t : ℝ, (1 - t) * x + t * x = x from fun _ => by ring]
  have hsum1 (g : Layer 0 → ℝ) : ∑ a, g a = g 0 :=
    Finset.sum_eq_single 0 (fun b _ hb => absurd (Fin.fin_one_eq_zero b) hb) (by simp)
  have top : Finset.Ioi (0 : Layer 0) = ∅ := by
    ext i
    rw [Fin.fin_one_eq_zero i]
    simp
  have pre (h v : ℝ) : lagOneTest φ Q (.diagonal 0 .pre) 0 0 h v = (2 * Q) * J h := by
    simp only [lagOneTest, lagOneDirection, zero_mul, sub_zero, add_zero, hgate, J]
    ring
  have post (h v : ℝ) : lagOneTest φ Q (.diagonal 0 .post) 0 0 h v = (2 * Q) * T h := by
    simp only [lagOneTest, lagOneDirection, zero_mul, sub_zero, add_zero, hgate, T]
    ring
  have ov (h v : ℝ) : lagOneTest φ Q .overlap 0 0 h v = Q * T h := by
    simp only [lagOneTest, lagOneDirection, zero_mul, sub_zero, add_zero, hgate, T]
    ring
  change (∫ r, lagOneTest φ Q test 0 0 (Training.hrow ξ r) (Training.vrow r) ∂stdPi (d + 1)) = _
  cases test with
  | overlap =>
    simp only [ov, integral_const_mul, hT]
    simp [lagCoefficient, LagTest.layer, lagCrossGram, show Fin.last 0 = (0 : Layer 0) from rfl,
      Finset.sum_filter, hsum1, hl, top, show V 0 = Q from rfl]
  | diagonal l kind =>
    have he : l = 0 := Fin.fin_one_eq_zero _
    subst l
    cases kind <;>
      simp [pre, post, integral_const_mul, hJ, hT, lagCoefficient, LagTest.layer, lagCrossGram,
        Finset.sum_filter, hsum1, hl, top, show V 0 = Q from rfl] <;> ring

/-- At one hidden layer the Gaussian row law and the two-step scaling give the full rate limit. -/
private theorem lag_one_variation (p : AbcParam 1) (hp : p.Pseudostable)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) (hl : p.layerR 0 = 0)
    {φ : ℝ → ℝ} (hφ : Smooth φ) (ξ : Input d) (test : LagTest 0) (F : ℝ → ℝ)
    (hF : ∀ a, AtLimit (lagChange (model p d φ) ξ a test 2) (F a)) :
    let V (i : Layer 0) := featureCov φ i.val ξ ξ
    let R i := lagRadial φ (V i)
    let A i := Limits.gaussAvg (fun x => deriv φ x ^ 2) (V i).toNNReal
    let S i := Limits.gaussAvg (fun x => (φ x * deriv φ x) ^ 2) (V i).toNNReal
    Tendsto (fun a => F a / a ^ 2) (𝓝[>] 0) (𝓝 (lagCoefficient p test V R A S)) := by
  intro V R A S
  let f (c : Fin 2 → ℝ) (r : Fin (d + 1) → ℝ) :=
    lagOneTest φ (Training.gram ξ ξ) test (c 0) (c 1) (Training.hrow ξ r) (Training.vrow r)
  let L (c : Fin 2 → ℝ) := ∫ r, f c r ∂stdPi (d + 1)
  obtain ⟨hc, hwidth⟩ := lag_initial_row_family f (lag_one_joint hφ ξ test)
  let e := p.initCost (Fin.last _) - p.stepCost (Fin.last _)
  have hscale : Tendsto (fun n => widthScale n e) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop (sub_pos.mpr hn)).comp tendsto_natCast_atTop_atTop
  letI : IsProbabilityMeasure (widthLaw 0 d) := by
    unfold widthLaw
    infer_instance
  have hquot (a : ℝ) (ha : 0 < a) : F a / a ^ 2 = L ![a ^ 2, 0] := by
    let θ (n : ℕ) : Fin 2 → ℝ := ![a ^ 2, widthScale n e / a]
    have ht : Tendsto θ atTop (𝓝 ![a ^ 2, 0]) := by
      apply tendsto_pi_nhds.mpr
      intro j
      fin_cases j
      · exact tendsto_const_nhds
      · simpa [θ] using hscale.div_const a
    obtain ⟨z, hz, hw⟩ := (Eventually.and (hF a) (hwidth θ _ ht)).exists
    apply (div_eq_iff (pow_ne_zero 2 ha.ne')).mpr
    apply tendsto_nhds_unique hz
    apply (hw.mul_const (a ^ 2)).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hnw
    rw [lag_one_eval p hp hn hl hφ ξ a ha.ne' test hnw (z n)]
    exact mul_comm _ _
  have hpath : Tendsto (fun a : ℝ => (![a ^ 2, 0] : Fin 2 → ℝ)) (𝓝[>] 0) (𝓝 0) := by
    apply tendsto_pi_nhds.mpr
    intro j
    fin_cases j
    · simpa using (((continuous_pow 2).tendsto' 0 0 (by simp)).mono_left
        (nhdsWithin_le_nhds : 𝓝[>] (0 : ℝ) ≤ 𝓝 0))
    · exact tendsto_const_nhds
  have hzero : L 0 = lagCoefficient p test V R A S := lag_one_center hφ p hl ξ test
  rw [← hzero]
  apply (hc.continuousAt.tendsto.comp hpath).congr'
  filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with a ha
  exact (hquot a ha).symm

/-- First variation of the executed step-two width limit in the squared probe rate. -/
private theorem lag_frozen_first_variation (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, ∀ (ξ : Input d), ξ ≠ 0 → ∀ (test : LagTest k) (F : ℝ → ℝ),
      (∀ a, AtLimit (lagChange (model p d φ) ξ a test 2) (F a)) →
      let V := fun i : Layer k => featureCov φ i.val ξ ξ
      let R := fun i => lagRadial φ (V i)
      let A := fun i => Limits.gaussAvg (fun x => deriv φ x ^ 2) (V i).toNNReal
      let S := fun i => Limits.gaussAvg (fun x => (φ x * deriv φ x) ^ 2) (V i).toNNReal
      Tendsto (fun a => F a / a ^ 2) (𝓝[>] 0) (𝓝 (lagCoefficient p test V R A S)) := by
  classical
  have hmaps : ∀ᶠ φ in paperActivations, PaperMap φ := by
    rw [paperActivations, Filter.eventually_sup, Filter.eventually_pure]
    refine ⟨Or.inl rfl, ?_⟩
    change ∀ᶠ σ in 𝓝[>] (0 : ℝ), PaperMap (sigmaGelu σ)
    filter_upwards [eventually_mem_nhdsWithin (a := (0 : ℝ)) (s := Set.Ioi 0)] with σ hσ
    exact Or.inr ⟨σ, hσ, rfl⟩
  filter_upwards [smooth_paper, hmaps] with φ hφ hmap
  intro ξ hξ test F hF
  dsimp only
  have hs : 1 / 2 < p.initCost (Fin.last _) := by linarith only [hp.2.2.1, hn]
  by_cases hone : k = 0 ∧ p.layerR 0 = 0
  · obtain ⟨rfl, hl⟩ := hone
    exact lag_one_variation p hp hn hl hφ ξ test F hF
  let N := model p d φ
  let V (l : Layer k) := featureCov φ l.val ξ ξ
  let R (l : Layer k) := lagRadial φ (V l)
  let A (l : Layer k) := Limits.gaussAvg (fun x => deriv φ x ^ 2) (V l).toNNReal
  let S (l : Layer k) := Limits.gaussAvg (fun x => (φ x * deriv φ x) ^ 2) (V l).toNNReal
  let j := test.layer
  let radial := match test with
    | .diagonal _ .pre => V j
    | _ => R j
  let terminal := match test with
    | .diagonal _ .pre => R j
    | _ => S j
  let factor : ℝ := match test with
    | .overlap => 1
    | .diagonal _ _ => 2
  let D (i : Layer k) := factor * (if i ≤ j ∧ p.layerR i = 0 then
    V i * lagCrossGram V R A S i j radial terminal else 0)
  have hsum : lagCoefficient p test V R A S = ∑ i, D i := by
    unfold lagCoefficient
    dsimp only
    rw [Finset.sum_filter, Finset.mul_sum]
    cases test <;> rfl
  change Tendsto _ _ (𝓝 (lagCoefficient p test V R A S))
  rw [hsum]
  choose B hB using fun (i : Layer k) (a : ℝ) => lag_block_limits N hφ hp hs ξ a test i
  let G (i : Layer k) (a : ℝ) := if p.layerR i = 0 then B i a else 0
  have hG (i : Layer k) (a : ℝ) : AtLimit (lagBlockChange N ξ a test i) (G i a) := hB i a
  apply lag_sum_variations N hφ ξ test F hF G hG D
  intro i
  by_cases hr : p.layerR i = 0
  case neg =>
    simpa only [G, D, hr, and_false, if_false, mul_zero, zero_div] using
      (tendsto_const_nhds : Tendsto (fun _ : ℝ => (0 : ℝ)) (𝓝[>] 0) (𝓝 0))
  by_cases hij : i ≤ j
  case neg =>
    have hz (a : ℝ) : G i a = 0 := by
      letI : IsProbabilityMeasure (widthLaw k d) := by
        unfold widthLaw
        infer_instance
      obtain ⟨z, h⟩ := (hG i a).exists
      apply tendsto_nhds_unique h
      exact tendsto_const_nhds.congr fun n =>
        (lag_block_above _ _ φ ξ j i (lt_of_not_ge hij) _).symm
    simpa only [D, hij, false_and, if_false, mul_zero, hz, zero_div] using
      (tendsto_const_nhds : Tendsto (fun _ : ℝ => (0 : ℝ)) (𝓝[>] 0) (𝓝 0))
  simp only [G, D, hij, hr, and_self, if_true]
  obtain ⟨M, hM⟩ := lag_frozen_pair_limits N hφ hp hs ξ test
  suffices h :
      Tendsto (fun a => B i a / a ^ 2) (𝓝[>] 0) (𝓝 (factor * (V i * M i))) ∧
      M j = (∏ t ∈ Finset.Ioi j, R t / V t) * terminal ∧
      ∀ l : Fin k, l.castSucc < j →
        M l.castSucc = A l.castSucc * M l.succ +
          (∏ t ∈ Finset.Ioi l.castSucc, R t / V t) *
            (radial / V j * ∏ t ∈ Finset.Ioo l.castSucc j, R t / V t) * S l.castSucc by
    rw [← lag_crossGram_of_regression V R A S M j radial terminal h.2.1 h.2.2 i hij]
    exact h.1
  -- The first limit needs scalar substitution for the normalized two-step block pairing:
  -- n^(q-s)/a vanishes at each fixed a > 0, then the secants at a = 0 become initial slopes.
  -- For the other two goals, hM gives the actual frozen Grams. Condition on the forward rows
  -- to recover the radial projection and the orthogonal Gaussian residual at every transpose.
  sorry

open private featureCov_diag_pos from TensorEngine.Proofs.TP4Class.Analytic.Stability

/-- Positive two-step energy and frozen-overlap variations beyond A6 [MP:292–296]. -/
theorem lag_variation (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, ∀ test : LagTest k, prefixRate p test.layer = 0 → ∃ (ξ : Input d) (a c : ℝ),
      ξ ≠ 0 ∧ 0 < a ∧ 0 < c ∧ 0 < featureCov φ (k + 1) ξ ξ ∧
        AtLimit (lagChange (model p d φ) ξ a test 1) 0 ∧
        AtLimit (lagChange (model p d φ) ξ a test 2) c := by
  classical
  let ξ : Input d := fun _ => 1
  have hx : ξ ≠ 0 := fun e => one_ne_zero (congrFun e (0 : Fin d))
  have hs : 1 / 2 < p.initCost (Fin.last _) := by linarith only [hp.2.2.1, hn]
  filter_upwards [smooth_paper, activation_witnesses, lag_reflected_slope,
    lag_frozen_first_variation p d hp hn] with φ hφ hw href hvar
  intro test hl
  let V := fun i : Layer k => featureCov φ i.val ξ ξ
  let R := fun i => lagRadial φ (V i)
  let A := fun i => Limits.gaussAvg (fun x => deriv φ x ^ 2) (V i).toNNReal
  let S := fun i => Limits.gaussAvg (fun x => (φ x * deriv φ x) ^ 2) (V i).toNNReal
  have hQ := featureCov_diag_pos hφ hw.1 ξ hx
  have hV (i : Layer k) : 0 < V i := hQ i.val
  have hR (i : Layer k) : 0 < R i := lag_radial_pos hφ href (hV i)
  obtain ⟨_, _, hf⟩ := hφ.2 φ (by simp)
  obtain ⟨_, _, hd⟩ := hφ.2 (deriv φ) (by simp)
  have hdc : Continuous (deriv φ) := hd.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have hA (i : Layer k) : 0 < A i := Limits.gaussAvg_sq_pos hdc
    (CLT.pseudoLipschitz_scalar_growth hd) hw.2 (Real.toNNReal_pos.mpr (hV i)).ne'
  have hseed : ∃ x, φ x * deriv φ x ≠ 0 := by
    by_contra! hall
    exact (ne_of_lt (href 1 zero_lt_one)) ((hall (-1)).trans (hall 1).symm)
  have hS (i : Layer k) : 0 < S i := Limits.gaussAvg_sq_pos (hφ.1.continuous.mul hdc)
    (CLT.pseudoLipschitz_scalar_growth (ψ := fun x => φ x * deriv φ x) (Programs.PseudoLipschitz.mul' hf hd))
    hseed (Real.toNNReal_pos.mpr (hV i)).ne'
  have hlim (a : ℝ) := lag_test_limit (model p d φ) hφ hp hs ξ a 2 test hl
  choose F hF using hlim
  have hD : 0 < lagCoefficient p test V R A S := lag_coefficient_pos p test hl hV hR hA hS
  have hquot : Tendsto (fun a => F a / a ^ 2) (𝓝[>] 0) (𝓝 (lagCoefficient p test V R A S)) :=
    hvar ξ hx test F hF
  have hright : ∀ᶠ a : ℝ in 𝓝[>] 0, 0 < a := eventually_mem_nhdsWithin
  obtain ⟨a, ha, hFa⟩ := (hright.and (hquot.eventually (eventually_gt_nhds hD))).exists
  have hc : 0 < F a := by
    simpa only [zero_mul] using (lt_div_iff₀ (sq_pos_of_ne_zero ha.ne')).mp hFa
  exact ⟨ξ, a, F a, hx, ha, hc, hQ (k + 1), lag_first_zero (model p d φ) hφ hp hn ξ a test, hF a⟩

theorem delayed_diagonal (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) (l : Layer k) (hl : prefixRate p l = 0) :
    ∀ᶠ φ in paperActivations, ∀ kind, DiagonalWitness (model p d φ) l kind 2 := by
  filter_upwards [lag_variation p d hp hn] with φ h
  intro kind
  obtain ⟨ξ, a, c, hx, ha, hc, _, _, h₂⟩ := h (.diagonal l kind) hl
  exact ⟨ξ, a, c, hx, ha, hc.ne', h₂⟩

/-- The diagonal Gram change is controlled by the initial RMS and the displacement. -/
private theorem abs_gram_self_sub_le {n : ℕ} (x y : Fin n → ℝ) :
    |Programs.Training.gram x x - Programs.Training.gram y y| ≤
      Soundness.rms (x - y) * (2 * Soundness.rms y + Soundness.rms (x - y)) := by
  have hgram (v : Fin n → ℝ) : Programs.Training.gram v v = Soundness.rms v ^ 2 := by
    simp only [Programs.Training.gram]
    rw [Soundness.rms_sq]
    simp only [pow_two]
  have hx : (fun i => y i + (x - y) i) = x := by
    funext i
    change y i + (x i - y i) = x i
    ring
  have hy : (fun i => x i + (-(x - y)) i) = y := by
    funext i
    change x i + -(x i - y i) = y i
    ring
  have hneg : Soundness.rms (-(x - y)) = Soundness.rms (x - y) := by
    simp only [Soundness.rms, Pi.neg_apply, neg_sq]
  have hxy : Soundness.rms x ≤ Soundness.rms y + Soundness.rms (x - y) := by
    simpa only [hx] using Soundness.rms_add_le y (x - y)
  have hyx : Soundness.rms y ≤ Soundness.rms x + Soundness.rms (x - y) := by
    simpa only [hy, hneg] using Soundness.rms_add_le x (-(x - y))
  have habs : |Soundness.rms x - Soundness.rms y| ≤ Soundness.rms (x - y) :=
    abs_le.mpr ⟨by linarith only [hyx], by linarith only [hxy]⟩
  have hsum := add_nonneg (Soundness.rms_nonneg x) (Soundness.rms_nonneg y)
  rw [hgram x, hgram y, show Soundness.rms x ^ 2 - Soundness.rms y ^ 2 =
    (Soundness.rms x - Soundness.rms y) * (Soundness.rms x + Soundness.rms y) by ring,
    abs_mul, abs_of_nonneg hsum]
  calc
    _ ≤ Soundness.rms (x - y) * (Soundness.rms x + Soundness.rms y) :=
      mul_le_mul_of_nonneg_right habs hsum
    _ ≤ Soundness.rms (x - y) * (2 * Soundness.rms y + Soundness.rms (x - y)) :=
      mul_le_mul_of_nonneg_left (by linarith only [hxy]) (Soundness.rms_nonneg _)

/-- A changed diagonal and bounded norms witness both definitions in that layer [MP:89–128]. -/
theorem moves_of_diagonal (N : Network k d) (hs : Stable N) {l kind t} (ht : 0 < t)
    (hw : DiagonalWitness N l kind t) : ∀ o, Moves N kind o l := by
  obtain ⟨ξ, a, c, hx, _, hc, hlim⟩ := hw
  let u := probe ξ a
  let s := gramChange N kind u t l ξ ξ
  have hcpos : 0 < |c| := abs_pos.mpr hc
  have hlow : ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, |c| / 2 ≤ |s n (z n)| := by
    unfold AtLimit at hlim
    filter_upwards [hlim] with z hz
    have hz : Tendsto (fun n => s n (z n)) atTop (𝓝 c) := hz
    have hcont : Continuous (fun r : ℝ => |r|) := continuous_abs
    have habs : Tendsto (fun n => |s n (z n)|) atTop (𝓝 |c|) := (hcont.tendsto c).comp hz
    exact (habs.eventually (eventually_gt_nhds (half_lt_self_iff.mpr hcpos))).mono fun _ hn => hn.le
  intro o
  refine ⟨u, t, ht, ?_⟩
  cases o with
  | kernel =>
    exact ⟨ξ, ξ, fun _ => |c| / 2, hlow.mono fun _ hz => ⟨half_pos hcpos, hz⟩⟩
  | displacement =>
    obtain ⟨B, hB, hinit⟩ := ((hs.1 ξ hx).1 kind l).1
    obtain ⟨C, hdisp⟩ := (hs.2 u t ξ).1 kind l
    let bound (f : ℕ → Input d → ℝ) : ℝ := 2 * B + |C f| + 1
    refine ⟨ξ, fun f => (|c| / 2) / bound f, ?_⟩
    filter_upwards [hlow, hinit, hdisp] with z hz hi hd
    have hbpos : 0 < bound (initialHistory N z) := by
      dsimp only [bound]
      linarith only [hB, abs_nonneg (C (initialHistory N z))]
    refine ⟨div_pos (half_pos hcpos) hbpos, ?_⟩
    filter_upwards [hz, hi, hd] with n hn hb hdelta
    apply (div_le_iff₀ hbpos).2
    let x := vector N kind (state N u t (z n)) l ξ
    let y := vector N kind (initWeights N.param (z n)) l ξ
    have hy : Soundness.rms y ≤ B := (le_abs_self _).trans (by
      simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hb)
    have hxy : Soundness.rms (x - y) ≤ C (initialHistory N z) :=
      (le_abs_self _).trans hdelta
    calc
      |c| / 2 ≤ |s n (z n)| := hn
      _ ≤ Soundness.rms (x - y) * (2 * Soundness.rms y + Soundness.rms (x - y)) :=
        abs_gram_self_sub_le x y
      _ ≤ Soundness.rms (x - y) * bound (initialHistory N z) :=
        mul_le_mul_of_nonneg_left (by
          dsimp only [bound]
          linarith only [hy, hxy, le_abs_self (C (initialHistory N z))]) (Soundness.rms_nonneg _)
      _ ≤ |Soundness.rms (change N kind u t l ξ (z n))| * bound (initialHistory N z) :=
        le_of_eq (congrArg (· * bound (initialHistory N z))
          (abs_of_nonneg (Soundness.rms_nonneg (change N kind u t l ξ (z n)))).symm)

def CubicResponse (N : Network k d) : Prop :=
  ∃ (ξ : Input d) (F : ℝ → ℝ), ξ ≠ 0 ∧ ContDiffAt ℝ 3 F 0 ∧ iteratedDeriv 3 F 0 ≠ 0 ∧
    ∀ a, AtLimit (logits N (probe ξ a) 1 ξ) (F a)

/-- Nonzero cubic coefficient from thm:tanhfunctionmoves / thm:geluFunctionMoves [MP:1003–1076]. -/
theorem immediate_cubic (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hr : p.r = 0) (hf : p.ReadoutTight) (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, CubicResponse (model p d φ) := by
  filter_upwards [smooth_paper, first_logit_cubic p d hp hr hf hn] with φ hφ hw
  obtain ⟨ξ, hx, hC, hD⟩ := hw
  exact ⟨ξ, _, hx, hC, hD, first_logit_limit (model p d φ) hφ hp hr hn ξ⟩

def DelayedResponse (N : Network k d) : Prop :=
  ∃ (ξ : Input d) (a c₁ c₂ : ℝ), ξ ≠ 0 ∧ 0 < a ∧ c₁ ≠ 0 ∧ c₂ ≠ 2 * c₁ ∧
    AtLimit (logits N (probe ξ a) 1 ξ) c₁ ∧ AtLimit (logits N (probe ξ a) 2 ξ) c₂

/-- A constant loss slope makes each kernel increment independent of initialization. -/
private theorem probe_kernelPath (K : Kernel d) (ξ : Input d) (a : ℝ)
    (g : Input d → ℝ) (t : ℕ) :
    kernelPath K (probe ξ a) g t ξ = g ξ - (t : ℝ) * a * K ξ ξ := by
  induction t with
  | zero => simp [kernelPath]
  | succ t ih =>
      change kernelPath K (probe ξ a) g t ξ -
        a * K ξ ξ * deriv id (kernelPath K (probe ξ a) g t ξ) = _
      rw [deriv_id, mul_one, ih, Nat.cast_succ]
      ring

/-- Project a panel onto a single displacement and compare its marginal with the width coupling. -/
private theorem probe_displacement_limit {N : Network k d} {K : Kernel d}
    (hK : KernelDynamics N K) (ξ : Input d) (a : ℝ) (t : ℕ) {c : ℝ}
    (hc : AtLimit (fun n z => logits N (probe ξ a) t ξ n z - initialLogit N ξ n z) c) :
    c = -((t : ℝ) * a * K ξ ξ) := by
  let D : Statistic k d := fun n z => logits N (probe ξ a) t ξ n z - initialLogit N ξ n z
  obtain ⟨law, hd⟩ := hK
  let project := fun v : Fin (t + 1) → Fin 1 → ℝ => v (Fin.last t) 0 - v 0 0
  have hcoord (j : Fin (t + 1)) : Continuous (fun v : Fin (t + 1) → Fin 1 → ℝ => v j 0) :=
    (continuous_apply (0 : Fin 1)).comp (continuous_apply j)
  have hproject : Continuous project := (hcoord (Fin.last t)).sub (hcoord 0)
  have hk : TendstoInDistribution D atTop (fun _ : Input d → ℝ => -((t : ℝ) * a * K ξ ξ))
      (drawLaw k d) law := by
    refine (TendstoInDistribution.continuous_comp hproject (hd (probe ξ a) t 1 (fun _ => ξ))).congr ?_ ?_
    · intro n
      exact ae_of_all _ fun z => by simp [project, Function.comp_def, D, logits, state, trajectory, initialLogit]
    · exact ae_of_all _ fun g => by
        simp [project, Function.comp_def, probe_kernelPath] <;> ring
  letI : IsProbabilityMeasure (widthLaw k d) := by unfold widthLaw; infer_instance
  have hm (n : ℕ) : MeasurePreserving (fun z : Samples k d => z n) (widthLaw k d) (drawLaw k d n) :=
    measurePreserving_eval_infinitePi (drawLaw k d) n
  have hdraw (n : ℕ) : AEMeasurable (D n) ((widthLaw k d).map (fun z => z n)) := by
    rw [(hm n).map_eq]
    exact hk.forall_aemeasurable n
  have hmap (n : ℕ) : (widthLaw k d).map (fun z => D n (z n)) = (drawLaw k d n).map (D n) := by
    change (widthLaw k d).map (D n ∘ fun z => z n) = _
    rw [← AEMeasurable.map_map_of_aemeasurable (hdraw n) (hm n).measurable.aemeasurable, (hm n).map_eq]
  have hg : TendstoInDistribution (fun n z => D n (z n)) atTop (fun _ : Samples k d => c)
      (fun _ => widthLaw k d) (widthLaw k d) :=
    tendstoInDistribution_of_ae_tendsto
      (fun n => (hdraw n).comp_measurable (hm n).measurable) measurable_const.aemeasurable hc
  have hf : TendstoInDistribution D atTop (fun _ : Samples k d => c) (drawLaw k d) (widthLaw k d) := by
    refine ⟨hk.forall_aemeasurable, measurable_const.aemeasurable, hg.tendsto.congr' ?_⟩
    exact Eventually.of_forall fun n => Subtype.ext (hmap n)
  simpa [Measure.map_const, dirac_eq_dirac_iff] using tendstoInDistribution_unique D hf hk

/-- Products of width scales add their exponents at positive widths. -/
private theorem lag_widthScale_add {n : ℕ} (hn : 0 < n) (s t : ℝ) :
    widthScale n (s + t) = widthScale n s * widthScale n t := by
  unfold widthScale
  rw [show -(s + t) = -s + -t by ring, Real.rpow_add (Nat.cast_pos.2 hn)]

/-- The first hidden step is unchanged when its backward seed and its step scale compensate. -/
private theorem lag_first_features (p q : AbcParam (k + 1)) (φ : ℝ → ℝ) (δ : ℝ)
    (hi : ∀ l : Layer k, p.initCost l.castSucc = q.initCost l.castSucc)
    (hs : p.initCost (Fin.last _) = q.initCost (Fin.last _) + δ)
    (hc : ∀ l : Layer k, q.stepCost l.castSucc = p.stepCost l.castSucc + δ)
    {n : ℕ} (hn : 0 < n) (z : Draw k d n) (ξ : Input d) (a : ℝ) (l : Layer k) :
    (trajectory p φ (probe ξ a) z 0).x φ ξ l = (trajectory q φ (probe ξ a) z 0).x φ ξ l ∧
    (trajectory p φ (probe ξ a) z 1).x φ ξ l = (trajectory q φ (probe ξ a) z 1).x φ ξ l := by
  let w := initWeights p z
  let v := initWeights q z
  have hzero := hi (0 : Layer k)
  change p.initCost 0 = q.initCost 0 at hzero
  have hi₀ : w.input = v.input := by simp only [w, v, initWeights, hzero]
  have hh₀ : w.hidden = v.hidden := by
    funext j i m
    simp only [w, v, initWeights, hi j.succ]
  have hh (j : Layer k) : w.h φ ξ j = v.h φ ξ j := by simp only [Weights.h, hi₀, hh₀]
  have hread (i : Fin n) : w.readout i = widthScale n δ * v.readout i := by
    simp only [w, v, initWeights, hs, lag_widthScale_add hn]
    ring
  have hback : ∀ (j : Layer k) (i : Fin n),
      w.back φ ξ j i = widthScale n δ * v.back φ ξ j i := by
    refine Fin.reverseInduction (motive := fun j => ∀ i : Fin n,
      w.back φ ξ j i = widthScale n δ * v.back φ ξ j i) ?_ ?_
    · intro i
      simp only [Weights.back, Fin.reverseInduction_last, hread, hh, mul_assoc]
    · intro j ih i
      have hrec (u : Weights k d n) :
          u.back φ ξ j.castSucc i =
            Ops.linearT 1 (u.hidden j) (u.back φ ξ j.succ) i * deriv φ (u.h φ ξ j.castSucc i) := by
        unfold Weights.back
        rw [Fin.reverseInduction_castSucc]
      rw [hrec w, hrec v, hh₀, hh, show w.back φ ξ j.succ = _ from funext ih]
      rw [Ops.linearT_smul, mul_assoc]
  let w₁ := w.step φ p (probe ξ a) 0
  let v₁ := v.step φ q (probe ξ a) 0
  have hi₁ : w₁.input = v₁.input := by
    funext i j
    simp only [w₁, v₁, Weights.step, probe, deriv_id, mul_one, hi₀, hback, hc 0, lag_widthScale_add hn]
    ring
  have hh₁ : w₁.hidden = v₁.hidden := by
    funext j i m
    simp only [w₁, v₁, Weights.step, probe, deriv_id, mul_one, hh₀, hback, hc j.succ,
      lag_widthScale_add hn, Weights.x, hh]
    ring
  change w.x φ ξ l = v.x φ ξ l ∧ w₁.x φ ξ l = v₁.x φ ξ l
  have hh' : w₁.h φ ξ l = v₁.h φ ξ l := by simp only [Weights.h, hi₁, hh₁]
  exact ⟨funext fun i => by simp only [Weights.x, hh], funext fun i => by simp only [Weights.x, hh']⟩

/-- The old readout's contraction vanishes on the strict initialization facet. -/
private theorem lag_old_readout_zero (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (he : 0 < N.param.initCost (Fin.last _) + N.param.r - 1)
    (u : Routine d) (t : ℕ) (ξ : Input d) :
    AtLimit (fun _ z => readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ) 0 := by
  let e := N.param.initCost (Fin.last _) + N.param.r - 1
  let s : Statistic k d := fun _ z => readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ
  obtain ⟨c, hc⟩ := represented_limit N hφ hp.1 hs (normalized s e)
    (encode_readout_terms N hφ hp u t ξ).2
  have hscale : Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop he).comp tendsto_natCast_atTop_atTop
  filter_upwards [hc] with z hz
  have h := hscale.mul hz
  rw [zero_mul] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  change widthScale n e * (s n (z n) / widthScale n e) = s n (z n)
  have hn' : widthScale n e ≠ 0 := (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) (-e)).ne'
  field_simp [hn'] <;> ring

/-- Cauchy–Schwarz bounds a row contraction by the two empirical RMS norms. -/
private theorem lag_abs_gram_le {n : ℕ} (v w : Fin n → ℝ) :
    |Training.gram v w| ≤ Soundness.rms v * Soundness.rms w := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Training.gram, Soundness.rms]
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hcs : |∑ i, v i * w i| ≤ Real.sqrt (∑ i, v i ^ 2) * Real.sqrt (∑ i, w i ^ 2) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    simpa only [abs_mul, sq_abs] using
      (Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun j => |v j|) (fun j => |w j|))
  rw [Training.gram, abs_div, abs_of_pos hn']
  calc _ ≤ (Real.sqrt (∑ i, v i ^ 2) * Real.sqrt (∑ i, w i ^ 2)) / n :=
      div_le_div_of_nonneg_right hcs hn'.le
    _ = Soundness.rms v * Soundness.rms w := by
      rw [← Soundness.sqrt_mul_rms v, ← Soundness.sqrt_mul_rms w]
      calc _ = ((Real.sqrt n) ^ 2 / n) * (Soundness.rms v * Soundness.rms w) := by ring
        _ = _ := by rw [Real.sq_sqrt hn'.le, div_self hn'.ne', one_mul]

/-- A vanishing RMS displacement contracts to zero against a row of convergent energy. -/
private theorem lag_gram_zero (v w : Rows k d) {c : ℝ}
    (hv : AtLimit (fun n z => Soundness.rms (v n z) ^ 2) 0)
    (hw : AtLimit (fun n z => Training.gram (w n z) (w n z)) c) :
    AtLimit (fun n z => Training.gram (w n z) (v n z)) 0 := by
  filter_upwards [hv, hw] with z hvz hwz
  have hv' : Tendsto (fun n => Soundness.rms (v n (z n))) atTop (𝓝 0) := by
    have hroot (n : ℕ) : Real.sqrt (Soundness.rms (v n (z n)) ^ 2) = Soundness.rms (v n (z n)) :=
      Real.sqrt_sq (Soundness.rms_nonneg _)
    have h := (Real.continuous_sqrt.tendsto 0).comp hvz
    rw [Real.sqrt_zero] at h
    exact h.congr hroot
  have hw' : Tendsto (fun n => Soundness.rms (w n (z n))) atTop (𝓝 (Real.sqrt c)) := by
    have h := (Real.continuous_sqrt.tendsto c).comp hwz
    refine h.congr fun n => ?_
    simp only [Function.comp_apply, Training.gram, Soundness.rms, pow_two]
  have hprod := hw'.mul hv'
  rw [mul_zero] at hprod
  rw [Metric.tendsto_nhds] at hprod ⊢
  intro ε hε
  filter_upwards [hprod ε hε] with n hn
  rw [Real.dist_eq, sub_zero] at hn ⊢
  exact (lag_abs_gram_le _ _).trans_lt ((le_abs_self _).trans_lt hn)

/-- The first two readout updates contract the features at their respective training steps. -/
private theorem probe_readout_updates (N : Network k d) (hq : N.param.ReadoutMaxUpdate)
    (ξ : Input d) (a : ℝ) {n : ℕ} (z : Draw k d n) :
    let w := initWeights N.param z
    let v := fun t => state N (probe ξ a) t z
    let x := fun t => (v t).x N.act ξ (Fin.last k)
    readoutUpdate w (v 1) N.act ξ = -a * Training.gram (x 1) (x 0) ∧
    readoutUpdate w (v 2) N.act ξ = -a * (Training.gram (x 2) (x 0) + Training.gram (x 2) (x 1)) := by
  let v := fun t => state N (probe ξ a) t z
  let x := fun t => (v t).x N.act ξ (Fin.last k)
  change N.param.stepCost (Fin.last _) = 1 at hq
  have ht (t : ℕ) (i : Fin n) :
      (v (t + 1)).readout i = (v t).readout i - a * (n : ℝ)⁻¹ * x t i := by
    simp only [v, x, state, trajectory, Weights.step, probe, deriv_id, mul_one, hq, widthScale, Real.rpow_neg_one]
  change readoutUpdate _ (v 1) N.act ξ = -a * Training.gram (x 1) (x 0) ∧
    readoutUpdate _ (v 2) N.act ξ = -a * (Training.gram (x 2) (x 0) + Training.gram (x 2) (x 1))
  constructor
  · simp only [readoutUpdate, Training.gram]
    calc _ = ∑ i, (-a * (x 1 i * x 0 i) / n) := Finset.sum_congr rfl fun i _ => by
          change ((v (0 + 1)).readout i - (v 0).readout i) * x 1 i = _
          rw [ht 0 i]
          ring
      _ = _ := by
          simp only [← Finset.sum_div, ← Finset.mul_sum]
          ring
  · simp only [readoutUpdate, Training.gram]
    calc _ = ∑ i, (-a * (x 2 i * x 0 i) / n + -a * (x 2 i * x 1 i) / n) :=
          Finset.sum_congr rfl fun i _ => by
            change ((v (1 + 1)).readout i - (v 0).readout i) * x 2 i = _
            rw [ht 1 i, ht 0 i]
            ring
      _ = _ := by
          rw [Finset.sum_add_distrib]
          simp only [← Finset.sum_div, ← Finset.mul_sum]
          ring

/-- On the lag update facet the second logit reads the frozen-feature overlap, twice [MP:498–509]. -/
theorem lag_readout_limits (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hq : N.param.ReadoutMaxUpdate)
    (hn : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _))
    (ξ : Input d) (a : ℝ) :
    let Q := featureCov N.act (k + 1) ξ ξ
    AtLimit (logits N (probe ξ a) 1 ξ) (-a * Q) ∧
      ∀ c, AtLimit (lagChange N ξ a .overlap 2) c →
        AtLimit (logits N (probe ξ a) 2 ξ) (-2 * a * (Q + c)) := by
  classical
  dsimp only
  let Q := featureCov N.act (k + 1) ξ ξ
  let δ := N.param.initCost (Fin.last _) - 1
  have hq' : N.param.stepCost (Fin.last _) = 1 := hq
  have hδ : 0 < δ := by
    dsimp [δ]
    linarith
  have hs : 1 / 2 < N.param.initCost (Fin.last _) := by
    dsimp [δ] at hδ
    linarith
  have hstrict : 0 < N.param.initCost (Fin.last _) + N.param.r - 1 := by simpa only [hr, add_zero] using hδ
  -- At the first step the smaller backward seed offsets the larger hidden step scales [MP:292–296].
  let p : AbcParam (k + 1) :=
    ⟨Fin.lastCases (motive := fun _ => ℝ) (N.param.a (Fin.last _) - δ / 2) (fun l => N.param.a l.castSucc),
     Fin.lastCases (motive := fun _ => ℝ) (N.param.b (Fin.last _) - δ / 2) (fun l => N.param.b l.castSucc),
     N.param.c + δ⟩
  have hpInit (l : Layer k) : N.param.initCost l.castSucc = p.initCost l.castSucc := by
    simp only [p, AbcParam.initCost, Fin.lastCases_castSucc]
  have hpStep (l : Layer k) : p.stepCost l.castSucc = N.param.stepCost l.castSucc + δ := by
    simp only [p, AbcParam.stepCost, Fin.lastCases_castSucc]
    ring
  have hpS : p.initCost (Fin.last _) = 1 := by
    simp only [p, δ, AbcParam.initCost, Fin.lastCases_last]
    ring
  have hpQ : p.stepCost (Fin.last _) = 1 := by
    calc p.stepCost (Fin.last _) = N.param.stepCost (Fin.last _) := by
           simp only [p, AbcParam.stepCost, Fin.lastCases_last]
           ring
      _ = 1 := hq'
  have hpLayer (l : Layer k) : δ ≤ p.layerR l := by
    have h : N.param.r ≤ N.param.layerR l := Finset.inf'_le _ (Finset.mem_univ l)
    rw [hr] at h
    simp only [AbcParam.layerR, AbcParam.bodyCost, min_eq_right hn.le] at h
    simp only [AbcParam.layerR, AbcParam.bodyCost, hpS, hpQ, min_self, hpStep]
    linarith only [h, hq']
  have hpRate : 0 < p.r :=
    hδ.trans_le ((Finset.le_inf'_iff Finset.univ_nonempty p.layerR).2 fun l _ => hpLayer l)
  have hpPrefix : 0 < prefixRate p (Fin.last k) := by
    apply hδ.trans_le
    unfold prefixRate
    exact (Finset.le_inf'_iff _ p.layerR).2 fun l _ => hpLayer l
  have hp' : p.Pseudostable := by
    refine ⟨⟨fun l => (hpInit l).symm.trans (hp.1.1 l), ?_⟩, hpRate.le, hpQ.symm.le, ?_⟩
    · rw [hpS]
      norm_num
    · rw [hpS]
      linarith
  have hs' : 1 / 2 < p.initCost (Fin.last _) := by
    rw [hpS]
    norm_num
  have hface' : 1 < p.initCost (Fin.last _) + p.r := by
    rw [hpS]
    linarith
  let M : Network k d := model p d N.act
  let X (b : ℝ) (t : ℕ) : Rows k d := fun _ z => (state N (probe ξ b) t z).x N.act ξ (Fin.last k)
  let Y (b : ℝ) (t : ℕ) : Rows k d := fun _ z => (state M (probe ξ b) t z).x M.act ξ (Fin.last k)
  let G (b : ℝ) (t s : ℕ) : Statistic k d := fun n z => Training.gram (X b t n z) (X b s n z)
  have hscale : N.param.initCost (Fin.last _) = p.initCost (Fin.last _) + δ := by
    rw [hpS]
    dsimp [δ]
    ring
  have hcompare (b : ℝ) (n : ℕ) (hn : 0 < n) (z : Draw k d n) :
      X b 0 n z = Y b 0 n z ∧ X b 1 n z = Y b 1 n z :=
    lag_first_features N.param p N.act δ hpInit hscale hpStep hn z ξ b (Fin.last k)
  have hsmall (b : ℝ) : AtLimit (fun n z => Soundness.rms (X b 1 n z - X b 0 n z) ^ 2) 0 := by
    have h := fixes_of_prefix_pos M hφ hp' hs' (Fin.last k) hpPrefix .post .displacement (probe ξ b) 1 ξ
    change AtLimit (fun n z => Soundness.rms (Y b 1 n z - Y b 0 n z) ^ 2) 0 at h
    filter_upwards [h] with z hz
    refine hz.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    obtain ⟨he₀, he₁⟩ := hcompare b n hn (z n)
    rw [he₀, he₁]
  have hclose (b : ℝ) (t : ℕ) : AtLimit (fun n z => G b t 1 n z - G b t 0 n z) 0 := by
    have he : EncodedRows N (X b t) := (encode_stage N hφ hp (probe ξ b) t).1.feature (Fin.last k) ξ
    obtain ⟨c, hc⟩ := represented_limit N hφ hp.1 hs (G b t t) (encode_row_gram N _ _ he he)
    have h := lag_gram_zero (fun n z => X b 1 n z - X b 0 n z) (X b t) (hsmall b) hc
    filter_upwards [h] with z hz
    refine hz.congr' (Eventually.of_forall fun n => ?_)
    simp only [G, Training.gram, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, sub_div]
  have hG₁ : AtLimit (G 1 0 1) Q := by
    obtain ⟨c, hc⟩ := deterministic_logit M hφ hp' hs' (probe ξ 1) 1 ξ
    have hD : AtLimit (fun n z => logits M (probe ξ 1) 1 ξ n z - initialLogit M ξ n z) c := by
      filter_upwards [hc, initial_zero M hφ hp'.1 hs' ξ] with z hz h₀
      simpa only [sub_zero] using hz.sub h₀
    have hcQ : c = -Q := by
      simpa [Q, M, model] using
        (probe_displacement_limit (readout_only_kernel M hφ hp' hpRate hface' hpQ) ξ 1 1 hD)
    rw [hcQ] at hD
    have hOld := lag_old_readout_zero M hφ hp' hs' (sub_pos.mpr hface') (probe ξ 1) 1 ξ
    filter_upwards [hD, hOld] with z hz hO
    have h := hO.sub hz
    rw [zero_sub, neg_neg] at h
    refine h.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    have he := logit_change (initWeights p (z n)) (state M (probe ξ 1) 1 (z n)) M.act ξ
    have hru := probe_readout_updates M hpQ ξ 1 (z n)
    dsimp only at hru
    have hu : readoutUpdate (initWeights p (z n)) (state M (probe ξ 1) 1 (z n)) M.act ξ = _ := hru.1
    rw [hu] at he
    change logits M (probe ξ 1) 1 ξ n (z n) - initialLogit M ξ n (z n) =
      -1 * Training.gram (Y 1 1 n (z n)) (Y 1 0 n (z n)) + _ at he
    change _ - (logits M (probe ξ 1) 1 ξ n (z n) - initialLogit M ξ n (z n)) = G 1 0 1 n (z n)
    obtain ⟨he₀, he₁⟩ := hcompare 1 n hn (z n)
    rw [he, ← he₀, ← he₁]
    have hsym : Training.gram (X 1 1 n (z n)) (X 1 0 n (z n)) = G 1 0 1 n (z n) := by
      simp only [G, Training.gram, mul_comm]
    rw [hsym]
    show _ - (_ + readoutOnFeatureChange (initWeights M.param (z n)) (state M (probe ξ 1) 1 (z n)) M.act ξ) = _
    ring
  have hQ (b : ℝ) : AtLimit (G b 0 0) Q := by
    filter_upwards [hG₁, hclose 1 0] with z h₁ hΔ
    have h := h₁.sub hΔ
    rw [sub_zero] at h
    refine h.congr' (Eventually.of_forall fun n => ?_)
    change G 1 0 1 n (z n) - (G 1 0 1 n (z n) - G 1 0 0 n (z n)) = G 1 0 0 n (z n)
    ring
  have hsym (b : ℝ) (t s n : ℕ) (z : Draw k d n) : G b t s n z = G b s t n z := by
    simp only [G, Training.gram, mul_comm]
  have hlog (t : ℕ) (n : ℕ) (z : Draw k d n) :
      logits N (probe ξ a) t ξ n z = initialLogit N ξ n z +
        readoutUpdate (initWeights N.param z) (state N (probe ξ a) t z) N.act ξ +
        readoutOnFeatureChange (initWeights N.param z) (state N (probe ξ a) t z) N.act ξ := by
    have h := logit_change (initWeights N.param z) (state N (probe ξ a) t z) N.act ξ
    change logits N (probe ξ a) t ξ n z - initialLogit N ξ n z = _ at h
    linarith only [h]
  constructor
  · filter_upwards [hQ a, hclose a 0, initial_zero N hφ hp.1 hs ξ,
      lag_old_readout_zero N hφ hp hs hstrict (probe ξ a) 1 ξ] with z hz hΔ h₀ hOld
    have hG : Tendsto (fun n => G a 0 1 n (z n)) atTop (𝓝 Q) := by
      have h := hz.add hΔ
      rw [add_zero] at h
      refine h.congr' (Eventually.of_forall fun n => ?_)
      ring
    have h := (h₀.add (hG.const_mul (-a))).add hOld
    simp only [zero_add, add_zero] at h
    refine h.congr' (Eventually.of_forall fun n => ?_)
    beta_reduce
    have hru := probe_readout_updates N hq ξ a (z n)
    dsimp only at hru
    rw [hlog, hru.1]
    rw [hsym a 0 1 n (z n)]
  · intro c hov
    filter_upwards [hQ a, hov, hclose a 2, initial_zero N hφ hp.1 hs ξ,
      lag_old_readout_zero N hφ hp hs hstrict (probe ξ a) 2 ξ] with z hz hovz hΔ h₀ hOld
    have hov' : Tendsto (fun n => G a 2 0 n (z n) - G a 0 0 n (z n)) atTop (𝓝 c) := by
      refine hovz.congr' (Eventually.of_forall fun n => ?_)
      beta_reduce
      rw [hsym a 2 0 n (z n)]
      simp only [lagChange, change, vector, G, X, state, trajectory, Training.gram,
        Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, sub_div]
    have h₂ : Tendsto (fun n => G a 2 0 n (z n)) atTop (𝓝 (Q + c)) := by
      refine (hz.add hov').congr' (Eventually.of_forall fun n => ?_)
      ring
    have h₃ : Tendsto (fun n => G a 2 1 n (z n)) atTop (𝓝 (Q + c)) := by
      have h := h₂.add hΔ
      rw [add_zero] at h
      refine h.congr' (Eventually.of_forall fun n => ?_)
      ring
    have h := (h₀.add ((h₂.add h₃).const_mul (-a))).add hOld
    have he : 0 + -a * ((Q + c) + (Q + c)) + 0 = -2 * a * (Q + c) := by ring
    rw [he] at h
    refine h.congr' (Eventually.of_forall fun n => ?_)
    beta_reduce
    have hru := probe_readout_updates N hq ξ a (z n)
    dsimp only at hru
    rw [hlog, hru.2]

/-- Constant slopes force equal increments for a fixed kernel [MP:139]. -/
theorem delayed_response (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hr : p.r = 0) (hf : p.ReadoutTight)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, DelayedResponse (model p d φ) := by
  have hq : p.ReadoutMaxUpdate := by
    rcases hf with hi | hu
    · have h := hp.2.2.1
      unfold AbcParam.ReadoutMaxInit at hi
      linarith
    · exact hu
  have hl : prefixRate p (Fin.last k) = 0 := by
    simpa [prefixRate, AbcParam.r, Fin.le_last] using hr
  filter_upwards [smooth_paper, lag_variation p d hp hn] with φ hφ hv
  obtain ⟨ξ, a, c, hx, ha, hc, hQ, _, hov⟩ := hv .overlap hl
  obtain ⟨h₁, h₂⟩ := lag_readout_limits (model p d φ) hφ hp hr hq hn ξ a
  let Q := featureCov φ (k + 1) ξ ξ
  exact ⟨ξ, a, -a * Q, -2 * a * (Q + c), hx, ha,
    mul_ne_zero (neg_ne_zero.mpr ha.ne') hQ.ne', by nlinarith [mul_pos ha hc], h₁, h₂ c hov⟩

/-- A fixed kernel has zero cubic response and equal increments on the constant-gradient probe [MP:139, 1103]. -/
theorem excludes_kernel (N : Network k d) (hz : ∀ ξ, AtLimit (initialLogit N ξ) 0)
    (hw : CubicResponse N ∨ DelayedResponse N) : Nontrivial N ∧ ¬ KernelRegime N := by
  letI : IsProbabilityMeasure (widthLaw k d) := by unfold widthLaw; infer_instance
  have displacement {ξ : Input d} {a c : ℝ} {t : ℕ}
      (h : AtLimit (logits N (probe ξ a) t ξ) c) :
      AtLimit (fun n z => logits N (probe ξ a) t ξ n z - initialLogit N ξ n z) c := by
    filter_upwards [h, hz ξ] with z ht h₀
    simpa only [sub_zero] using ht.sub h₀
  have nontrivial {ξ : Input d} {a c : ℝ}
      (h : AtLimit (logits N (probe ξ a) 1 ξ) c) (hc : c ≠ 0) : Nontrivial N := by
    intro ht
    obtain ⟨z, hz₀, hzc⟩ := (Eventually.and (ht (probe ξ a) 1 ξ) (displacement h)).exists
    exact hc (tendsto_nhds_unique hzc hz₀)
  rcases hw with ⟨ξ, F, _, _, hD, hF⟩ | ⟨ξ, a, c₁, c₂, _, _, hc₁, hc₂, h₁, h₂⟩
  · have hex : ∃ a, F a ≠ 0 := by
      by_contra! hall
      apply hD
      rw [show F = fun _ => 0 from funext hall]
      simp [iteratedDeriv_const]
    obtain ⟨a, ha⟩ := hex
    refine ⟨nontrivial (hF a) ha, ?_⟩
    rintro ⟨K, _, hK⟩
    have hlinear : F = fun b => (-K ξ ξ) * id b := by
      funext b
      rw [probe_displacement_limit hK ξ b 1 (displacement (hF b))]
      simp <;> ring
    apply hD
    rw [hlinear, iteratedDeriv_const_mul_field]
    norm_num [iteratedDeriv_id]
  · refine ⟨nontrivial h₁ hc₁, ?_⟩
    rintro ⟨K, _, hK⟩
    have he₁ := probe_displacement_limit hK ξ a 1 (displacement h₁)
    have he₂ := probe_displacement_limit hK ξ a 2 (displacement h₂)
    apply hc₂
    norm_num at he₁ he₂
    nlinarith

/-- A diagonal Gaussian moment is positive for a nonzero continuous activation or slope. -/
private theorem gaussianPair_diag_pos {g : ℝ → ℝ} {C : ℝ} {m : ℕ} {K : Kernel d} {ξ : Input d}
    (hg : Limits.PseudoLipschitz (fun x : Fin 1 → ℝ => g (x 0)) C m)
    (hq : 0 < K ξ ξ) (hne : ∃ x, g x ≠ 0) : 0 < gaussianPair K g ξ ξ := by
  let q := K ξ ξ
  let v := q.toNNReal
  have hv : v ≠ 0 := (Real.toNNReal_pos.2 hq).ne'
  have hc : Continuous g := hg.continuous.comp
    (continuous_pi fun _ : Fin 1 => continuous_id)
  have hm₁ := measurePreserving_eval (fun _ : Fin 1 => gaussianReal 0 v) (0 : Fin 1)
  have hi : Integrable (fun x => g x ^ 2) (gaussianReal 0 v) := by
    rw [← hm₁.map_eq]
    exact (integrable_map_measure (hc.pow 2).aestronglyMeasurable hm₁.measurable.aemeasurable).2
      (Limits.integrable_pi_gaussian hg.sq (fun _ => v))
  obtain ⟨x, hx⟩ := hne
  have hopen : IsOpen (Function.support fun x => g x ^ 2) :=
    isOpen_ne_fun (hc.pow 2) continuous_const
  have hvol : 0 < volume (Function.support fun x => g x ^ 2) :=
    hopen.measure_pos volume ⟨x, pow_ne_zero 2 hx⟩
  have hpos : 0 < Limits.gaussAvg (fun x => g x ^ 2) v :=
    (integral_pos_iff_support_of_nonneg (fun _ => sq_nonneg _) hi).2
      (pos_iff_ne_zero.2 fun h => hvol.ne' (gaussianReal_absolutelyContinuous' 0 hv h))
  have hsq : Real.sqrt q ^ 2 = q := Real.sq_sqrt hq.le
  have hdiv : q / Real.sqrt q = Real.sqrt q :=
    (div_eq_iff (Real.sqrt_pos.2 hq).ne').2 (by nlinarith)
  have hm₂ : MeasurePreserving (fun z : Fin 2 → ℝ => z 0) (stdPi 2) (gaussianReal 0 1) :=
    measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) 0
  have hmeas : AEStronglyMeasurable (fun y => g (Real.sqrt q * y) ^ 2)
      ((stdPi 2).map (fun z => z 0)) := by
    have hcont : Continuous (fun y => g (Real.sqrt q * y) ^ 2) := by fun_prop
    exact hcont.aestronglyMeasurable
  have heq : gaussianPair K g ξ ξ = Limits.gaussAvg (fun x => g x ^ 2) v := by
    calc
      gaussianPair K g ξ ξ = ∫ z : Fin 2 → ℝ, g (Real.sqrt q * z 0) ^ 2 ∂stdPi 2 := by
        change (∫ z : Fin 2 → ℝ, g (Real.sqrt q * z 0) *
          g ((q / Real.sqrt q) * z 0 + Real.sqrt (q - (q / Real.sqrt q) ^ 2) * z 1) ∂stdPi 2) = _
        rw [hdiv, hsq]
        simp only [sub_self, Real.sqrt_zero, zero_mul, add_zero, pow_two]
      _ = ∫ y, g (Real.sqrt q * y) ^ 2 ∂gaussianReal 0 1 := by
        rw [← hm₂.map_eq]
        exact (integral_map hm₂.measurable.aemeasurable hmeas).symm
      _ = Limits.gaussAvg (fun x => g x ^ 2) v := by
        rw [Limits.gaussAvg_eq_std (fun x => g x ^ 2) (hc.pow 2).measurable v, Real.coe_sqrt]
        simp only [v, Real.coe_toNNReal q hq.le]
  rw [heq]
  exact hpos

/-- A surviving positive diagonal on the tangent face changes the logit [MP:766–772]. -/
theorem positive_r_nontrivial (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hne : ∃ x, deriv N.act x ≠ 0)
    (hp : N.param.Pseudostable) (hr : 0 < N.param.r) (hf : N.param.ReadoutTight) : Nontrivial N := by
  classical
  let ξ : Input d := fun _ => 1
  have hd : 0 < (d : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne d)
  have hξ : 0 < Training.gram ξ ξ := by
    simpa [ξ, Training.gram, div_self hd.ne'] using (zero_lt_one : (0 : ℝ) < 1)
  have hneφ : ∃ x, N.act x ≠ 0 := by
    by_contra! hz
    obtain ⟨x, hx⟩ := hne
    rw [show N.act = fun _ => 0 from funext hz] at hx
    exact hx (by simp)
  obtain ⟨C, m, hact⟩ := hφ.2 N.act (by simp)
  obtain ⟨C', m', hder⟩ := hφ.2 (deriv N.act) (by simp)
  have hcov (j : ℕ) : 0 < featureCov N.act j ξ ξ := by
    induction j with
    | zero => exact hξ
    | succ j ih => exact gaussianPair_diag_pos hact ih hneφ
  have hbody (l : Layer k) : 0 < bodyKernel N l ξ ξ := by
    unfold bodyKernel
    refine mul_pos (hcov l.val) (Finset.prod_pos fun j _ => ?_)
    split
    · exact gaussianPair_diag_pos hder (hcov j.val) hne
    · exact zero_lt_one
  have hblock (l : Layer k) : 0 ≤
      if N.param.initCost (Fin.last _) + N.param.layerR l = 1 then bodyKernel N l ξ ξ else 0 := by
    split
    · exact (hbody l).le
    · exact le_rfl
  have hdiag : 0 < tangentKernel N ξ ξ := by
    unfold tangentKernel
    rcases hf with hi | hq
    · obtain ⟨l, _, hl⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty N.param.layerR
      change N.param.r = N.param.layerR l at hl
      have he : N.param.initCost (Fin.last _) + N.param.layerR l = 1 := by
        rw [← hl]
        exact hi
      have hsum := Finset.single_le_sum (fun j _ => hblock j) (Finset.mem_univ l)
      rw [if_pos he] at hsum
      refine add_pos_of_nonneg_of_pos ?_ ((hbody l).trans_le hsum)
      split
      · exact (hcov (k + 1)).le
      · exact le_rfl
    · change N.param.stepCost (Fin.last _) = 1 at hq
      rw [if_pos hq]
      exact add_pos_of_pos_of_nonneg (hcov (k + 1)) (Finset.sum_nonneg fun j _ => hblock j)
  intro ht
  have h := probe_displacement_limit (positive_r_kernel N hφ hp hr).2 ξ 1 1 (ht (probe ξ 1) 1 ξ)
  norm_num at h
  linarith

theorem zero_r_response (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) (hr : p.r = 0) (hf : p.ReadoutTight) :
    ∀ᶠ φ in paperActivations, Nontrivial (model p d φ) ∧ ¬ KernelRegime (model p d φ) := by
  by_cases hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)
  · filter_upwards [smooth_paper, immediate_cubic p d hp hr hf hn] with φ hφ h
    exact excludes_kernel _ (deterministic_of_zero_r _ hφ hp hr).1 (.inl h)
  · filter_upwards [smooth_paper, delayed_response p d hp hr hf (lt_of_not_ge hn)] with φ hφ h
    exact excludes_kernel _ (deterministic_of_zero_r _ hφ hp hr).1 (.inr h)

end TensorEngine.TP4Class.Analytic
