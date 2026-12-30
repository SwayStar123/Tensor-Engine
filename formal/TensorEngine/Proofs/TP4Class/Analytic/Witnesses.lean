import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import TensorEngine.Proofs.LinearAdjoint
import TensorEngine.Proofs.TP4Class.Analytic.FirstStep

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
open private first_comp_pl from TensorEngine.Proofs.TP4Class.Analytic.FirstStep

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

open private ProbePoint ProbeRows probeFilter probe_limit probe_pos probe_rate probe_power
  liftRows rowSize NearRows near_refl near_add near_lip near_matrix near_transpose near_gram
  near_size near_product_gate near_zero_mul encoded_size encoded_initial_mat encoded_seeded_back
  initRow seededBack frozenBack replace_readout_h linearProbe secondProbeState lagAction
  firstExponent secondExponent lag_action_eq lag_action_limit probe_lipschitz featureCov_diag_pos
  from TensorEngine.Proofs.TP4Class.Analytic.Stability

/-- The initialized test adjoint uses its own stopping layer, also for intermediate diagonals. -/
private abbrev lagTestBack (N : Network k d) (ξ : Input d) (t : LagTest k) (l : Layer k) : Rows k d :=
  fun _ z =>
    let w := initWeights N.param z
    lagFrozenBack w N.act ξ t.layer (lagFrozenSeed w N.act ξ t) l

/-- Seeding the ordinary backward pass with the frozen last feature gives the overlap adjoint. -/
private theorem lag_overlap_back (N : Network k d) (ξ : Input d) (l : Layer k) {n : ℕ} (z : Draw k d n) :
    frozenBack N ξ l n z = lagTestBack N ξ .overlap l n z := by
  let w := initWeights N.param z
  let v : Weights k d n := {w with readout := w.x N.act ξ (Fin.last k)}
  change v.back N.act ξ l = lagFrozenBack w N.act ξ (Fin.last k) _ l
  induction l using Fin.reverseInduction with
  | last =>
    funext i
    simp only [Weights.back, Fin.reverseInduction_last, lagFrozenBack, if_pos rfl, v,
      replace_readout_h, ↓reduceIte]
    rfl
  | cast j ih =>
    have hj : Fin.last k ≠ j.castSucc := (show j.castSucc < Fin.last k from j.isLt).ne'
    funext i
    rw [Weights.back, Fin.reverseInduction_castSucc, lagFrozenBack, Fin.reverseInduction_castSucc,
      if_neg hj]
    change Ops.linearT 1 (w.hidden j) (v.back N.act ξ j.succ) i * deriv N.act (v.h N.act ξ j.castSucc i) = _
    rw [ih] <;> rfl

/-- On the iterated rate and width filter the live source has a frozen limit and each row returns to initialization. -/
private theorem lag_step_two_rows (N : Network k d) (hφ : Smooth N.act)
    (hL : GenX.Lip N.act ∧ GenX.Lip (deriv N.act)) (hp : N.param.Pseudostable)
    (hn : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _)) (ξ : Input d) :
    let w := fun x : ProbePoint k d => initWeights N.param (x.2.1 x.2.2)
    let v := secondProbeState N ξ
    ∀ l : Layer k, NearRows (fun x => (v x).h N.act ξ l) (fun x => (w x).h N.act ξ l) ∧
      (N.param.layerR l = 0 → NearRows
        (fun x i => hiddenUpdate (w x) (v x) N.act ξ l i / x.1 ^ 2)
        (fun x i => featureCov N.act l.val ξ ξ * liftRows (frozenBack N ξ l) x i)) := by
  intro w v
  have hs : 1 / 2 < N.param.initCost (Fin.last _) := by linarith only [hp.2.2.1, hn]
  have he (l : Layer k) : secondExponent N l = N.param.layerR l := by
    simp only [secondExponent, AbcParam.layerR, min_eq_right hn.le]
  have h₂ (l : Layer k) : 0 ≤ secondExponent N l := by
    rw [he]
    exact hp.2.1.trans (Finset.inf'_le _ (Finset.mem_univ l))
  have h₁ (l : Layer k) : 0 ≤ firstExponent N l := by
    have h := h₂ l
    change 0 ≤ N.param.stepCost (Fin.last _) + N.param.bodyCost l at h
    change 0 ≤ N.param.initCost (Fin.last _) + N.param.bodyCost l
    linarith only [hn, h]
  let Q (l : Layer k) := featureCov N.act l.val ξ ξ
  have hF (l : Layer k) : EncodedRows N (frozenBack N ξ l) :=
    encoded_seeded_back hφ hp.1 ξ (encode_initial_vector N hφ hp.1 .post (Fin.last k) ξ) l
  have hA (l : Layer k) := lag_action_limit hφ hL hp.1 hs ξ hn h₁ l (fun j _ => h₂ j)
  have hu (l : Layer k) : NearRows (fun x => hiddenUpdate (w x) (v x) N.act ξ l) 0 := by
    have hsize : Tendsto (rowSize fun x i => Q l * liftRows (frozenBack N ξ l) x i) (probeFilter k d)
        (𝓝 (|Q l| * (encoded_size hφ hp.1 hs (hF l)).choose)) :=
      ((encoded_size hφ hp.1 hs (hF l)).choose_spec.const_mul |Q l|).congr fun x =>
        (Soundness.rms_smul _ _).symm
    have hbound := near_size (hA l) hsize
    have hc := ((probe_rate (k := k) (d := d)).pow 2).mul (probe_power (k := k) (d := d) (h₂ l))
    simp only [zero_pow (by norm_num : 2 ≠ 0), zero_mul] at hc
    apply (near_zero_mul hc hbound).congr'
    filter_upwards [probe_pos (k := k) (d := d)] with x hx
    rw [lag_action_eq N ξ l x hx.1 hx.2]
  have hpre (l : Layer k) : NearRows (fun x => (v x).h N.act ξ l) (fun x => (w x).h N.act ξ l) := by
    induction l using Fin.induction with
    | zero =>
      apply (hu 0).congr
      intro x
      change Soundness.rms (hiddenUpdate (w x) (v x) N.act ξ 0 - 0) =
        Soundness.rms ((v x).h N.act ξ 0 - (w x).h N.act ξ 0)
      rw [← lag_input_change (w x) (v x), sub_zero]
    | succ j ih =>
      have h := near_add (near_matrix N hp.1 j (near_lip hL.1 ih)) (hu j.succ)
      apply h.congr
      intro x
      congr 1
      funext i
      simp only [hiddenUpdate, Fin.cases_succ, weights_h_succ, w, Weights.x, Ops.linear_apply,
        Pi.sub_apply, Pi.add_apply, Pi.zero_apply, add_zero, sub_mul, Finset.sum_sub_distrib, mul_one]
      ring
  intro l
  refine ⟨hpre l, fun hl => ?_⟩
  apply (hA l).congr'
  filter_upwards [probe_pos (k := k) (d := d)] with x hx
  rw [lag_action_eq N ξ l x hx.1 hx.2, he, hl]
  simp [widthScale, pow_ne_zero 2 hx.1.ne', mul_div_cancel_left₀]

/-- A secant can be evaluated at an intermediate point with displacement bounded by its endpoint displacement. -/
private theorem lag_secant_point {φ : ℝ → ℝ} (hφ : Smooth φ) (x y : ℝ) :
    ∃ u, |u - x| ≤ |y - x| ∧ deriv φ u = derivativeMean φ x y := by
  rcases lt_trichotomy x y with h | rfl | h
  · obtain ⟨u, hu, hdu⟩ := exists_deriv_eq_slope φ h hφ.1.continuous.continuousOn hφ.1.differentiableOn
    refine ⟨u, ?_, ?_⟩
    · rw [abs_of_pos (sub_pos.mpr hu.1), abs_of_pos (sub_pos.mpr h)]
      linarith only [hu.2]
    · rw [hdu, derivativeMean_change hφ]
      field_simp [sub_ne_zero.mpr h.ne'] <;> ring
  · refine ⟨x, le_rfl, ?_⟩
    simp [derivativeMean, show ∀ t : ℝ, (1 - t) * x + t * x = x from fun _ => by ring]
  · obtain ⟨u, hu, hdu⟩ := exists_deriv_eq_slope φ h hφ.1.continuous.continuousOn hφ.1.differentiableOn
    refine ⟨u, ?_, ?_⟩
    · rw [abs_of_neg (sub_neg.mpr hu.2), abs_of_neg (sub_neg.mpr h)]
      linarith only [hu.1]
    · rw [hdu]
      apply (div_eq_iff (sub_ne_zero.mpr h.ne')).2
      linarith only [derivativeMean_change hφ x y, show
        derivativeMean φ x y * (x - y) = -((y - x) * derivativeMean φ x y) by ring]

/-- Empirical fourth moments of the initialized row control multiplication by the moving secant. -/
private theorem lag_near_pull {N : Network k d} (hφ : Smooth N.act)
    (hL : GenX.Lip N.act ∧ GenX.Lip (deriv N.act)) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) {H Y b : ProbeRows k d} {B : Rows k d}
    (hY : NearRows Y H) (hb : NearRows b (liftRows B)) (hB : EncodedRows N B) :
    NearRows (fun x i => b x i * derivativeMean N.act (H x i) (Y x i))
      (fun x i => liftRows B x i * deriv N.act (H x i)) := by
  choose u hu hgate using lag_secant_point hφ
  let U : ProbeRows k d := fun x i => u (H x i) (Y x i)
  have hU : NearRows U H := by
    apply squeeze_zero (fun x => Soundness.rms_nonneg _) _ hY
    intro x
    simpa only [one_mul] using Soundness.rms_le_mul_rms (zero_le_one : (0 : ℝ) ≤ 1)
      (u := U x - H x) (v := Y x - H x) (fun i => by simpa only [one_mul, Pi.sub_apply, U] using hu (H x i) (Y x i))
  obtain ⟨L, hL₀, hLip⟩ := hL.1
  have hcap (y : ℝ) : |deriv N.act y| ≤ L :=
    norm_deriv_le_of_lip' (𝕜 := ℝ) (f := N.act) (x₀ := y) hL₀ (Eventually.of_forall fun x => hLip x y)
  have h := near_product_gate hL.2 hL₀ hcap hU hb
    (encoded_size hφ hi hs (encoded_mul N hB hB)).choose_spec
  simpa only [U, hgate] using h

/-- Recover the outer limit from the iterated filter using the fixed-rate almost-sure limits. -/
private theorem lag_outer_limit (X : ℝ → Statistic k d) (B : ℝ → ℝ) {c : ℝ}
    (hB : ∀ a, AtLimit (X a) (B a))
    (h : Tendsto (fun x : ProbePoint k d => X x.1 x.2.2 (x.2.1 x.2.2) / x.1 ^ 2)
      (probeFilter k d) (𝓝 c)) :
    Tendsto (fun a => B a / a ^ 2) (𝓝[>] 0) (𝓝 c) := by
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  apply Metric.tendsto_nhds.mpr
  intro ε hε
  have hh := Metric.tendsto_nhds.mp h (ε / 2) (half_pos hε)
  change ∀ᶠ a : ℝ in 𝓝[>] 0, ∀ᵐ z ∂widthLaw k d, ∀ᶠ n : ℕ in atTop,
    dist (X a n (z n) / a ^ 2) c < ε / 2 at hh
  filter_upwards [hh] with a ha
  obtain ⟨z, hz, hw⟩ := (ha.and (hB a)).exists
  have hd := (hw.div_const (a ^ 2)).dist (tendsto_const_nhds (x := c))
  exact (le_of_tendsto hd (hz.mono fun _ hn => hn.le)).trans_lt (half_lt_self hε)

/-- At its own layer the transported block picks out just the current local update. -/
private theorem lag_pair_self {n : ℕ} (w v : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (l : Layer k) (b : Fin n → ℝ) :
    lagBlockPair w v φ ξ l b l = Training.gram b (hiddenUpdate w v φ ξ l) := by
  cases l using Fin.cases with
  | zero => simp [lagBlockPair]
  | succ j =>
    change (if j.succ = j.succ then _ else 0) +
      lagBlockPair w v φ ξ j.castSucc (lagPull w v φ ξ j.castSucc (Ops.linearT 1 (w.hidden j) b)) j.succ = _
    rw [if_pos rfl, lag_block_above w v φ ξ _ _ j.castSucc_lt_succ, add_zero]

/-- At a live block, taking the squared-rate quotient freezes both the source and the transported test. -/
private theorem lag_live_block_variation (N : Network k d) (hφ : Smooth N.act)
    (hL : GenX.Lip N.act ∧ GenX.Lip (deriv N.act)) (hp : N.param.Pseudostable)
    (hn : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _))
    (ξ : Input d) (test : LagTest k) (i : Layer k) (hi : i ≤ test.layer) (hr : N.param.layerR i = 0)
    (B : ℝ → ℝ) (hB : ∀ a, AtLimit (lagBlockChange N ξ a test i) (B a))
    (m : ℝ) (hm : AtLimit (fun n z => Training.gram (lagTestBack N ξ .overlap i n z)
      (lagTestBack N ξ test i n z)) m) :
    let c : ℝ := match test with | .overlap => 1 | .diagonal _ _ => 2
    Tendsto (fun a => B a / a ^ 2) (𝓝[>] 0) (𝓝 (c * (featureCov N.act i.val ξ ξ * m))) := by
  intro c
  let Q := featureCov N.act i.val ξ ξ
  let w (x : ProbePoint k d) := initWeights N.param (x.2.1 x.2.2)
  let v := secondProbeState N ξ
  let F := frozenBack N ξ i
  let S : ProbeRows k d := fun x t => hiddenUpdate (w x) (v x) N.act ξ i t / x.1 ^ 2
  let T : ProbeRows k d := fun x t => Q * liftRows F x t
  have hs : 1 / 2 < N.param.initCost (Fin.last _) := by linarith only [hp.2.2.1, hn]
  have eF : EncodedRows N F := encoded_seeded_back hφ hp.1 ξ
    (encode_initial_vector N hφ hp.1 .post (Fin.last k) ξ) i
  have hrows := lag_step_two_rows N hφ hL hp hn ξ
  have hS : NearRows S T := (hrows i).2 hr
  have hT := (encoded_size hφ hp.1 hs (encoded_mul N (encoded_const N Q) eF)).choose_spec
  let P (l : Layer k) := ∀ (b : ProbeRows k d) (Y : Rows k d), EncodedRows N Y →
    NearRows b (liftRows Y) → (∀ n z t, Y n z t = c * lagTestBack N ξ test l n z t) →
    Tendsto (fun x => lagBlockPair (w x) (v x) N.act ξ l (b x) i / x.1 ^ 2)
      (probeFilter k d) (𝓝 (c * (Q * m)))
  have atSource : P i := by
    intro b Y eY hb hY
    have h₀ : Tendsto (fun x => Training.gram (T x) (liftRows Y x)) (probeFilter k d)
        (𝓝 (c * (Q * m))) := by
      have h := (probe_limit hm).const_mul (c * Q)
      rw [← mul_assoc c Q m]
      apply h.congr
      intro x
      change (c * Q) * Training.gram _ _ = Training.gram _ _
      dsimp only [T, liftRows, F]
      unfold Training.gram
      rw [← mul_div_assoc, Finset.mul_sum]
      apply congrArg (fun s : ℝ => s / x.2.2)
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [hY, lag_overlap_back]
      ring
    have h₁ := near_gram hb (show Tendsto (rowSize T) _ _ from hT)
    have hTb : Tendsto (fun x => Training.gram (T x) (b x)) (probeFilter k d) (𝓝 (c * (Q * m))) := by
      simpa only [sub_add_cancel, zero_add] using h₁.add h₀
    have hbT := hTb.congr (fun x => show Training.gram (T x) (b x) = Training.gram (b x) (T x) by
      simp only [Training.gram, mul_comm])
    have h₂ := near_gram hS (near_size hb (encoded_size hφ hp.1 hs eY).choose_spec)
    have hlim : Tendsto (fun x => Training.gram (b x) (S x)) (probeFilter k d) (𝓝 (c * (Q * m))) := by
      simpa only [sub_add_cancel, zero_add] using h₂.add hbT
    apply hlim.congr
    intro x
    rw [lag_pair_self]
    simp only [S, Training.gram, ← mul_div_assoc, ← Finset.sum_div]
    ring
  have pull (l : Fin k) (hl : l.succ ≤ test.layer) (hil : i ≠ l.succ) (prev : P l.castSucc) : P l.succ := by
    intro b Y eY hb hY
    let U : Rows k d := fun n z => Ops.linearT 1 ((initWeights N.param z).hidden l) (Y n z)
    let Z : Rows k d := fun n z t => U n z t * deriv N.act ((initWeights N.param z).h N.act ξ l.castSucc t)
    let b' : ProbeRows k d := fun x => lagPull (w x) (v x) N.act ξ l.castSucc
      (Ops.linearT 1 ((w x).hidden l) (b x))
    have eU : EncodedRows N U := encoded_initial_mat hp.1 l true eY
    have eZ : EncodedRows N Z := encoded_mul N eU (encoded_map N
      (encode_initial_vector N hφ hp.1 .pre l.castSucc ξ) (deriv N.act) (hφ.2 _ (by simp)))
    have hb'' := lag_near_pull (B := U) hφ hL hp.1 hs (hrows l.castSucc).1
      (near_transpose N hp.1 l hb) eU
    have hb' : NearRows b' (liftRows Z) := hb''
    have hZ (n : ℕ) (z : Draw k d n) (t : Fin n) : Z n z t = c * lagTestBack N ξ test l.castSucc n z t := by
      have hne := (l.castSucc_lt_succ.trans_le hl).ne'
      have hy : Y n z = fun u => c * lagTestBack N ξ test l.succ n z u := funext (hY n z)
      dsimp only [Z, U]
      rw [hy, Ops.linearT_smul]
      simp only [lagTestBack, lagFrozenBack, Fin.reverseInduction_castSucc, if_neg hne]
      ring
    apply (prev b' Z eZ hb' hZ).congr
    intro x
    simp only [lagBlockPair, Fin.induction_succ, if_neg hil, zero_add, b']
  have transport (l : Layer k) (hil : i ≤ l) (hl : l ≤ test.layer) : P l := by
    induction l using Fin.induction with
    | zero =>
      have he : i = 0 := le_antisymm hil (Fin.zero_le _)
      exact he ▸ atSource
    | succ l ih =>
      rcases hil.eq_or_lt with he | hlt
      · exact he ▸ atSource
      · exact pull l hl hlt.ne (ih (show i ≤ l.castSucc from Nat.le_of_lt_succ hlt)
          (l.castSucc_lt_succ.trans_le hl).le)
  have self {n : ℕ} (z : Draw k d n) :
      lagTestBack N ξ test test.layer n z = lagFrozenSeed (initWeights N.param z) N.act ξ test := by
    let W := initWeights N.param z
    have stop (l : Layer k) (y : Fin n → ℝ) : lagFrozenBack W N.act ξ l y l = y := by
      cases l using Fin.lastCases <;> simp only [lagFrozenBack, Fin.reverseInduction_last,
        Fin.reverseInduction_castSucc, ↓reduceIte]
    exact stop _ _
  apply lag_outer_limit _ B hB
  let Y : Rows k d := fun _ z t => c * lagFrozenSeed (initWeights N.param z) N.act ξ test t
  have hY (n : ℕ) (z : Draw k d n) (t : Fin n) : Y n z t = c * lagTestBack N ξ test test.layer n z t := by
    rw [self]
  refine transport test.layer hi le_rfl (fun x => lagSeed (w x) (v x) N.act ξ test) Y ?_ ?_ hY
  · apply encoded_mul N (encoded_const N c)
    cases test with
    | overlap =>
      exact encoded_mul N (encode_initial_vector N hφ hp.1 .post _ ξ)
        (encoded_map N (encode_initial_vector N hφ hp.1 .pre _ ξ) (deriv N.act) (hφ.2 _ (by simp)))
    | diagonal l kind =>
      cases kind with
      | pre => exact encode_initial_vector N hφ hp.1 .pre l ξ
      | post =>
        exact encoded_mul N (encode_initial_vector N hφ hp.1 .post l ξ)
          (encoded_map N (encode_initial_vector N hφ hp.1 .pre l ξ) (deriv N.act) (hφ.2 _ (by simp)))
  · cases test with
    | overlap =>
      have h := lag_near_pull (B := initRow N ξ (Fin.last k)) hφ hL hp.1 hs (hrows (Fin.last k)).1
        (near_refl _) (encode_initial_vector N hφ hp.1 .post (Fin.last k) ξ)
      have hY1 : liftRows Y = fun x i => liftRows (initRow N ξ (Fin.last k)) x i *
          deriv N.act ((w x).h N.act ξ (Fin.last k) i) := by
        funext x i
        change 1 * ((w x).x N.act ξ (Fin.last k) i * deriv N.act ((w x).h N.act ξ (Fin.last k) i)) = _
        exact one_mul _
      rw [hY1]
      exact h
    | diagonal l kind =>
      cases kind with
      | pre =>
        have h := near_add (hrows l).1 (near_refl (fun x => (w x).h N.act ξ l))
        simpa only [Y, c, lagSeed, lagFrozenSeed, liftRows, two_mul, Pi.add_def, w] using h
      | post =>
        let X := initRow N ξ l
        have eX : EncodedRows N X := encode_initial_vector N hφ hp.1 .post l ξ
        have h := near_add (near_lip hL.1 (hrows l).1) (near_refl (liftRows X))
        have h' := lag_near_pull (B := fun n z i => X n z i + X n z i) hφ hL hp.1 hs (hrows l).1 h
          (encoded_add N eX eX)
        have hY2 : liftRows Y = fun x i => liftRows (fun n z i => X n z i + X n z i) x i *
            deriv N.act ((w x).h N.act ξ l i) := by
          funext x i
          change 2 * ((w x).x N.act ξ l i * deriv N.act ((w x).h N.act ξ l i)) =
            ((w x).x N.act ξ l i + (w x).x N.act ξ l i) * deriv N.act ((w x).h N.act ξ l i)
          ring
        rw [hY2]
        exact h'

/-- Pair the stopped adjoint with the preactivation that generated its incoming Gaussian row. -/
private abbrev lagRadialLimit (N : Network k d) (ξ : Input d) (t : LagTest k) (l : Layer k) (r : ℝ) :=
  AtLimit (fun n z => Training.gram ((initWeights N.param z).h N.act ξ l) (lagTestBack N ξ t l n z)) r

/-- The conditional mean of a reverse matrix action uses the radial moment at the next layer. -/
private def lagIncoming (N : Network k d) (ξ : Input d) (t : LagTest k) (l : Layer k) (a : ℝ) : Prop :=
  (l = t.layer → a = 1) ∧ ∀ u : Fin k, l = u.castSucc → l < t.layer →
    lagRadialLimit N ξ t u.succ (featureCov N.act u.succ.val ξ ξ * a)

open private firstOp firstOp_forward firstOp_reverse firstOp_reuse firstOldRead
  first_reads_pl first_eg_pl first_col_at first_matrix_action first_old_prefix
  first_prefix_eg firstForwardSlot first_slots_cover firstHatCoef
  firstPopInput first_hat_seed first_hat_gram first_fresh_hat first_reused_hat firstSeedCoef
  first_seed_gram jet_diag_pair from TensorEngine.Proofs.TP4Class.Analytic.FirstStep
open private weights_h_zero from TensorEngine.Proofs.TP4Class.Analytic.Program

section FrozenProjection

open NoRank.Initial GenX
open scoped MatrixOrder

/-- The two downward passes use separate columns of the same transpose. -/
private def lagEnd (k : ℕ) (lane : Bool) : ℕ := if lane then 3*k else 2*k

/-- Index a hidden matrix in the downward pass for its lane. -/
private def lagRevSlot (lane : Bool) (j : Fin k) : Fin (3*k) :=
  ⟨lagEnd k lane - 1 - j.val, by have := j.isLt; cases lane <;> simp [lagEnd] <;> omega⟩

/-- The first lane tracks the frozen overlap and the second stops at the requested test. -/
private def lagLane (t : LagTest k) (lane : Bool) : LagTest k := if lane then t else .overlap

/-- A stopped adjoint starts at the derivative of its half-energy or frozen overlap. -/
private def lagSeedValue (φ : ℝ → ℝ) (t : LagTest k) (h : ℝ) : ℝ :=
  match t with
  | .diagonal _ .pre => h
  | _ => φ h * deriv φ h

/-- Read a stopped seed directly, and gate the transpose column below its stop. -/
private def lagBackRead {b : ℕ} (N : Network k d) (ξ : Input d) (t : LagTest k)
    (lane : Bool) (l : Layer k) (x : Fin (d+1+b) → ℝ) : ℝ :=
  let h := firstOldRead ξ l x
  if l = (lagLane t lane).layer then lagSeedValue N.act (lagLane t lane) h
  else if l = Fin.last k then 0
  else eg x (d+1+(lagEnd k lane-1-l.val)) * deriv N.act h

/-- One forward sweep followed by the overlap and the test sweep, each in reverse layer order. -/
private def lagTape (N : Network k d) (ξ : Input d) (t : LagTest k) : Program k (d+1) 0 where
  mat s := match firstOp k s with
    | .forward j | .reverse j => some j
    | .reuse j => some j.rev
    | .stop => none
  tr s := match firstOp k s with
    | .reverse _ | .reuse _ => true
    | _ => false
  σ _ := 1
  φ s _ x := match firstOp k s with
    | .forward j => N.act (firstOldRead ξ j.castSucc x)
    | .reverse j => lagBackRead N ξ t false j.succ x
    | .reuse j => lagBackRead N ξ t true j.rev.succ x
    | .stop => 0
  ψ _ _ _ := 0

variable (N : Network k d) (ξ : Input d) (t : LagTest k)
set_option quotPrecheck false in
local notation "Pₗ" => lagTape N ξ t
set_option quotPrecheck false in
local notation "Kₗ" => (3*k)
set_option quotPrecheck false in
local notation "Dₗ" => (d+1)
set_option quotPrecheck false in
local notation "Zₗ" => (Pₗ).limitRow 0 1 Kₗ Fin.elim0
set_option quotPrecheck false in
local notation "Cₗ" => firstHatCoef Pₗ Kₗ Fin.elim0
set_option quotPrecheck false in
local notation "Iₗ" => firstPopInput Pₗ Kₗ Fin.elim0
set_option quotPrecheck false in
local notation "Hₗ" => (fun (l : Layer k) (z : Fin (Dₗ+Kₗ) → ℝ) => firstOldRead ξ l (Zₗ z))
set_option quotPrecheck false in
local notation "Bₗ" => (fun lane (l : Layer k) (z : Fin (Dₗ+Kₗ) → ℝ) => lagBackRead N ξ t lane l (Zₗ z))

/-- The slot labels and their inputs are independent of the scalar registers. -/
private lemma lag_reverse_slot (lane : Bool) (j : Fin k) :
    (Pₗ).mat (lagRevSlot lane j) = some j ∧ (Pₗ).tr (lagRevSlot lane j) = true ∧
    ∀ c x, (Pₗ).input (lagRevSlot lane j) c x = lagBackRead N ξ t lane j.succ x := by
  cases lane with
  | false => simp [lagRevSlot, lagEnd, lagTape, firstOp_reverse, Program.input]
  | true =>
    have hj := j.isLt
    have he : (lagRevSlot true j).val = 2*k+j.rev.val := by
      change 3*k-1-j.val = 2*k+j.rev.val
      rw [Fin.val_rev]
      omega
    have hop : firstOp k (lagRevSlot true j).val = .reuse j.rev := by
      rw [he]
      exact firstOp_reuse j.rev
    simp [lagTape, Program.input, hop]

/-- Reading a stopped adjoint preserves pseudo-Lipschitz regularity. -/
private lemma lag_read_pl {b : ℕ} (hφ : Smooth N.act) (lane : Bool) (l : Layer k) :
    Plx (firstOldRead (b := b) ξ l) ∧ Plx (lagBackRead (b := b) N ξ t lane l) := by
  have ho : Plx (firstOldRead (b := b) ξ l) :=
    (first_reads_pl (a := 0) (b := b) N hφ ξ 0 l (fun _ _ => 0) id
      (fun _ => plx_const 0) (fun _ => plx_coord _)).1
  have hx := first_comp_pl (g := N.act) hφ (by simp) ho
  have hd := first_comp_pl (g := deriv N.act) hφ (by simp) ho
  refine ⟨ho, ?_⟩
  unfold lagBackRead
  dsimp only
  split
  · cases lagLane t lane with
    | overlap => exact hx.mul hd
    | diagonal j kind => cases kind with
      | pre => exact ho
      | post => exact hx.mul hd
  · split
    · exact plx_const 0
    · exact (first_eg_pl (m := d+1+b) (a := d+1+b) id (fun _ => plx_coord _) _).mul hd

/-- Lift a scalar-free pseudo-Lipschitz row test to the initial-vector master. -/
private lemma lag_joint {s r : ℕ} {f : (Fin r → ℝ) → ℝ} (hf : Plx f) :
    Joint (fun (_ : Fin s → ℝ) x => f x) := by
  obtain ⟨L, p, h⟩ := hf.pl
  exact (LocPL.comp_pl h (Θ := ℝ) (θ₀ := 0)
    (F := fun i _ (x : Fin (s+r) → ℝ) => x (Fin.natAdd s i)) (fun _ => plx_coord _)).pl_at

/-- Every matrix instruction reads a jointly pseudo-Lipschitz input. -/
private lemma lag_tape_regular (hφ : Smooth N.act) (s : ℕ) : Joint ((Pₗ).input s) := by
  cases he : firstOp k s with
  | forward j =>
    simpa only [lagTape, Program.input, he] using lag_joint (s := 0+s)
      (first_comp_pl (g := N.act) hφ (by simp) (lag_read_pl (b := s) N ξ t hφ false j.castSucc).1)
  | reverse j =>
    simpa only [lagTape, Program.input, he] using
      lag_joint (s := 0+s) (lag_read_pl (b := s) N ξ t hφ false j.succ).2
  | reuse j =>
    simpa only [lagTape, Program.input, he] using
      lag_joint (s := 0+s) (lag_read_pl (b := s) N ξ t hφ true j.rev.succ).2
  | stop =>
    simpa only [lagTape, Program.input, he] using
      (lag_joint (s := 0+s) (plx_const (m := Dₗ+s) (0 : ℝ)))

/-- Both reverse passes find their own matrix exactly once in the preceding forward sweep. -/
private lemma lag_opposites (lane : Bool) (j : Fin k) :
    (∀ i : Fin j.val, cls (Pₗ).matIndex (Pₗ).tr i ≠ oppClass (Pₗ).matIndex (Pₗ).tr (firstForwardSlot j)) ∧
    (∀ i : Fin (lagRevSlot lane j).val,
      cls (Pₗ).matIndex (Pₗ).tr i = oppClass (Pₗ).matIndex (Pₗ).tr (lagRevSlot lane j) ↔ i.val = j.val) := by
  have fwd (v : Fin k) : (Pₗ).matIndex v.val = v.castSucc ∧ (Pₗ).tr v.val = false := by
    simp [lagTape, Program.matIndex, firstOp_forward]
  have hj := j.isLt
  have hmeta := lag_reverse_slot N ξ t lane j
  have hm : (Pₗ).matIndex (lagRevSlot lane j) = j.castSucc := by simp [Program.matIndex, hmeta.1]
  constructor
  · intro i h
    exact ((cls_eq_opp_iff _ _).1 h).2
      ((fwd ⟨i, i.isLt.trans hj⟩).2.trans (fwd j).2.symm)
  · intro i
    rw [cls_eq_opp_iff, hm, hmeta.2.1]
    constructor
    · rintro ⟨hi, ht⟩
      have hu : i.val < 3*k := i.isLt.trans (lagRevSlot lane j).isLt
      rcases first_slots_cover (⟨i, hu⟩ : Fin (3*k)) with ⟨u, he⟩ | ⟨u, he⟩ | ⟨u, he⟩
      · have hv : i.val = u.val := congrArg Fin.val he
        rw [hv, (fwd u).1] at hi
        exact hv.trans (congrArg Fin.val (Fin.castSucc_inj.mp hi))
      · have hv : i.val = 2*k-1-u.val := congrArg Fin.val he
        exact (ht (by simp [hv, lagTape, firstOp_reverse])).elim
      · have hv : i.val = 2*k+u.val := congrArg Fin.val he
        exact (ht (by simp [hv, lagTape, firstOp_reuse])).elim
    · intro he
      exact ⟨by rw [he, (fwd j).1], by simp [he, (fwd j).2]⟩

/-- The stopped row agrees with its defining seed at the stopping layer. -/
private lemma lag_seed_at {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ) (y : LagTest k)
    (i : Fin n) : lagFrozenSeed w φ ξ y i = lagSeedValue φ y (w.h φ ξ y.layer i) := by
  cases y with
  | overlap => rfl
  | diagonal j kind => cases kind <;> rfl

/-- Replay the three passes on the given draw, stopping each adjoint at its own seed. -/
private lemma lag_replay (hi : N.param.InitStable) {n : ℕ} (z : Draw k d n) :
    let row := fun (s : ℕ) (i : Fin n) => Fin.append (z.1 i) ((Pₗ).rows s Fin.elim0 z i)
    (∀ (l : Layer k) i, firstOldRead ξ l (row Kₗ i) = (initWeights N.param z).h N.act ξ l i) ∧
    ∀ lane l i, lagBackRead N ξ t lane l (row Kₗ i) = lagTestBack N ξ (lagLane t lane) l n z i := by
  let w := initWeights N.param z
  let row (s : ℕ) (i : Fin n) := Fin.append (z.1 i) ((Pₗ).rows s Fin.elim0 z i)
  let arg (s : ℕ) (i : Fin n) := (Pₗ).input s (Fin.append Fin.elim0 fun j : Fin s =>
    (Pₗ).momentAt s Fin.elim0 z j) (row s i)
  have col {s T : ℕ} (hs : s < T) (j : Fin k) (hm : (Pₗ).mat s = some j) (i : Fin n) :
      eg (row T i) (Dₗ+s) = (if (Pₗ).tr s then Ops.linearT (1 / Real.sqrt n) (blk z.2 j) (arg s)
        else Ops.linear (1 / Real.sqrt n) (blk z.2 j) (arg s)) i := by
    rw [first_col_at Pₗ Fin.elim0 z hs i]
    have hm' : (Pₗ).matIndex s = j.castSucc := by simp [Program.matIndex, hm]
    have hw : blk (zeroExtend z.2) ((Pₗ).matIndex s) = blk z.2 j := by
      rw [hm']
      funext a b
      simp only [blk, zeroExtend, Fin.snoc_castSucc]
    have hx : IV.inpV (Pₗ).σ (fixed (Pₗ).input Fin.elim0) (fixed (Pₗ).ψ Fin.elim0) z.1
        ((Pₗ).rows s Fin.elim0 z) = arg s := by
      funext a
      exact one_mul _
    simp only [Program.rows, IV.gvarsV, Fin.snoc_last, hw, hx]
  have old (l : Layer k) : ∀ T, l.val ≤ T → ∀ i, firstOldRead ξ l (row T i) = w.h N.act ξ l i := by
    induction l using Fin.induction with
    | zero =>
      intro T _ i
      have h₀ : N.param.initCost 0 = 0 := by simpa [AbcParam.firstIndicator] using hi.1 (0 : Layer k)
      simp only [firstOldRead, Fin.val_zero, if_true, row, Fin.append_left, weights_h_zero, w,
        initWeights, h₀, widthScale, neg_zero, Real.rpow_zero, one_mul]
      exact (Training.hid_Ue z.1 ξ i).symm
    | succ j ih =>
      intro T hT i
      have hm : (Pₗ).mat j.val = some j := by simp [lagTape, firstOp_forward]
      have ht : (Pₗ).tr j.val = false := by simp [lagTape, firstOp_forward]
      have hx : arg j.val = w.x N.act ξ j.castSucc := by
        funext a
        simp only [arg, lagTape, Program.input, firstOp_forward, Weights.x]
        exact congrArg N.act (ih j.val le_rfl a)
      simp only [firstOldRead, Fin.val_succ, Nat.succ_ne_zero, if_false, Nat.add_sub_cancel]
      rw [col (Nat.lt_of_succ_le hT) j hm i, ht, hx, weights_h_succ]
      exact (first_matrix_action N hi z j _ i).1
  have back (lane : Bool) (l : Layer k) : ∀ T, k ≤ T → lagEnd k lane - l.val ≤ T → ∀ i,
      lagBackRead N ξ t lane l (row T i) = lagTestBack N ξ (lagLane t lane) l n z i := by
    induction l using Fin.reverseInduction with
    | last =>
      intro T hT _ i
      by_cases e : Fin.last k = (lagLane t lane).layer
      · simp only [lagBackRead, if_pos e, lagTestBack, lagFrozenBack, Fin.reverseInduction_last,
          if_pos e.symm, lag_seed_at]
        exact congrArg (lagSeedValue N.act (lagLane t lane)) ((old (Fin.last k) T hT i).trans
          (congrArg (fun l => w.h N.act ξ l i) e))
      · simp only [lagBackRead, if_neg e, if_pos rfl, lagTestBack, lagFrozenBack,
          Fin.reverseInduction_last, if_neg (Ne.symm e), Pi.zero_apply, ↓reduceIte]
    | cast j ih =>
      intro T hT hr i
      have hj := j.isLt
      have hOld := old j.castSucc T (j.isLt.le.trans hT) i
      by_cases e : j.castSucc = (lagLane t lane).layer
      · simp only [lagBackRead, if_pos e, lagTestBack, lagFrozenBack, Fin.reverseInduction_castSucc,
          if_pos e.symm, lag_seed_at]
        exact congrArg (lagSeedValue N.act (lagLane t lane)) (hOld.trans
          (congrArg (fun l => w.h N.act ξ l i) e))
      · let s := lagRevSlot lane j
        have step : k ≤ s.val ∧ lagEnd k lane-j.succ.val ≤ s.val ∧ s.val < T := by
          cases lane <;> simp only [s, lagRevSlot, lagEnd, Fin.val_succ, Fin.val_castSucc,
            Bool.false_eq_true, if_false, if_true] at hr ⊢ <;> omega
        have hmeta := lag_reverse_slot N ξ t lane j
        have hx : arg s.val = lagTestBack N ξ (lagLane t lane) j.succ n z := funext fun a =>
          (hmeta.2.2 _ _).trans (ih s.val step.1 step.2.1 a)
        have ne : j.castSucc ≠ Fin.last k := (show j.castSucc < Fin.last k from hj).ne
        simp only [lagBackRead, if_neg e, if_neg ne, lagTestBack, lagFrozenBack,
          Fin.reverseInduction_castSucc, if_neg (Ne.symm e), hOld]
        rw [show eg (row T i) (Dₗ+(lagEnd k lane-1-j.castSucc.val)) = _ from
          col step.2.2 j hmeta.1 i, hmeta.2.1, if_pos rfl, hx, (first_matrix_action N hi z j _ i).2]
        all_goals rfl
  refine ⟨fun l => old l Kₗ (by have := l.isLt; omega), fun lane l => back lane l Kₗ (by omega) ?_⟩
  cases lane <;> simp [lagEnd] <;> omega

/-- A test of the full tape has the master-theorem limit on the original width coupling. -/
private lemma lag_population_limit (hφ : Smooth N.act) (f : (Fin (Dₗ+Kₗ) → ℝ) → ℝ) (hf : Plx f) :
    AtLimit (fun n z => (∑ i, f (Fin.append (z.1 i) ((Pₗ).rows Kₗ Fin.elim0 z i))) / n)
      (∫ z, f (Zₗ z) ∂stdPi (Dₗ+Kₗ)) := by
  letI : IsProbabilityMeasure (widthLaw k d) := by unfold widthLaw; infer_instance
  let o : Readout 0 Dₗ Kₗ := .test (fun _ x => f x)
  have ho : o.Regular := lag_joint hf
  exact master_initial_ae Pₗ 0 1 (fun s _ => lag_tape_regular N ξ t hφ s)
    (fun _ _ => Or.inl (plx_const 0).pl) (widthLaw k d) (fun n z => z n)
    (widthLaw_gaussianDraws k d) (fun _ _ => Fin.elim0) Fin.elim0
    (ae_of_all _ fun _ => tendsto_const_nhds) o ho

/-- Products of the decoded rows can be read at every layer of one common population tape. -/
private lemma lag_population_grams (hφ : Smooth N.act) (hi : N.param.InitStable) (l : Layer k) :
    (∀ lane, lagRadialLimit N ξ (lagLane t lane) l (∫ z, Hₗ l z * Bₗ lane l z ∂stdPi (Dₗ+Kₗ))) ∧
    AtLimit (fun n z => Training.gram (lagTestBack N ξ .overlap l n z) (lagTestBack N ξ t l n z))
      (∫ z, Bₗ false l z * Bₗ true l z ∂stdPi (Dₗ+Kₗ)) := by
  have hr := lag_read_pl (b := Kₗ) N ξ t hφ
  constructor
  · intro lane
    have h := lag_population_limit N ξ t hφ _ ((hr lane l).1.mul (hr lane l).2)
    filter_upwards [h] with z hz
    exact hz.congr fun n => congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ =>
      congrArg₂ (· * ·) ((lag_replay N ξ t hi (z n)).1 l i) ((lag_replay N ξ t hi (z n)).2 lane l i))
  · have h := lag_population_limit N ξ t hφ _ ((hr false l).2.mul (hr true l).2)
    filter_upwards [h] with z hz
    exact hz.congr fun n => congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ =>
      congrArg₂ (· * ·) ((lag_replay N ξ t hi (z n)).2 false l i) ((lag_replay N ξ t hi (z n)).2 true l i))

/-- One width statistic has at most one deterministic almost-sure limit. -/
private lemma lag_unique {s : Statistic k d} {x y : ℝ} (hx : AtLimit s x) (hy : AtLimit s y) : x = y := by
  letI : IsProbabilityMeasure (widthLaw k d) := by unfold widthLaw; infer_instance
  obtain ⟨z, hx, hy⟩ := (hx.and hy).exists
  exact tendsto_nhds_unique hx hy

/-- Restricting the terminal row to an instruction preserves its matrix input. -/
private lemma lag_inputs (lane : Bool) (j : Fin k) (z : Fin (Dₗ+Kₗ) → ℝ) :
    Iₗ (firstForwardSlot j) z = N.act (Hₗ j.castSucc z) ∧ Iₗ (lagRevSlot lane j) z = Bₗ lane j.succ z := by
  have hj := j.isLt
  constructor
  · change 1 * (Pₗ).input j.val _ (IV.rowPrefix (firstForwardSlot j).isLt.le (Zₗ z)) = _
    simp only [lagTape, Program.input, firstOp_forward, one_mul]
    exact congrArg N.act (first_old_prefix (firstForwardSlot j).isLt.le ξ j.castSucc le_rfl _)
  · let s := lagRevSlot lane j
    have hs : j.succ.val ≤ s.val := by
      cases lane <;> dsimp [s, lagRevSlot, lagEnd] <;> omega
    change 1 * (Pₗ).input s.val _ (IV.rowPrefix s.isLt.le (Zₗ z)) = _
    rw [one_mul, (lag_reverse_slot N ξ t lane j).2.2]
    simp only [lagBackRead, first_old_prefix s.isLt.le ξ j.succ hs]
    by_cases hstop : j.succ = (lagLane t lane).layer
    · simp only [if_pos hstop]
    · by_cases hlast : j.succ = Fin.last k
      · simp only [if_neg hstop, if_pos hlast]
      · have hv : j.val+1 ≠ k := fun he => hlast (Fin.ext he)
        have he : Dₗ+(lagEnd k lane-1-j.succ.val) < Dₗ+s.val := by
          cases lane <;> dsimp [s, lagRevSlot, lagEnd] <;> omega
        simp only [if_neg hstop, if_neg hlast, first_prefix_eg s.isLt.le he]

/-- The first preactivation uses the input columns and later preactivations use forward hats. -/
private def lagHCoef (l : Layer k) : Fin (Dₗ+Kₗ) → ℝ :=
  Fin.cases (motive := fun _ => Fin (Dₗ+Kₗ) → ℝ) (firstSeedCoef (k := k) ξ 0)
    (fun j => Cₗ (firstForwardSlot j)) l

/-- Fresh forward uses and the Gaussian input columns give linear preactivation rows. -/
private lemma lag_forward_hat (hφ : Smooth N.act) (l : Layer k) (z : Fin (Dₗ+Kₗ) → ℝ) :
    Hₗ l z = dotProduct (lagHCoef N ξ t l) z := by
  cases l using Fin.cases with
  | zero =>
    let x (i : Fin Dₗ) := z (Fin.castAdd Kₗ i)
    have he (i : Fin Dₗ) : Zₗ z (Fin.castAdd Kₗ i) = x i := by
      have h := IV.zV_init (Pₗ).matIndex (Pₗ).tr (Pₗ).σ (fixed (Pₗ).input Fin.elim0) (fixed (Pₗ).ψ Fin.elim0)
        (0 : Fin Dₗ → ℝ) (CFC.sqrt (1 : Matrix (Fin Dₗ) (Fin Dₗ) ℝ)) Kₗ z i
      simpa [x, Program.limitRow, CFC.sqrt_one, Matrix.one_apply, ite_mul] using h
    have hd : dotProduct (firstSeedCoef (k := k) ξ 0) z = Training.rowZ ξ ξ x 0 := by
      simp only [dotProduct, firstSeedCoef, Fin.sum_univ_add, Fin.append_left, Fin.append_right, Pi.zero_apply,
        zero_mul, Finset.sum_const_zero, add_zero, Training.rowZ_sum, x]
    simp only [lagHCoef, Fin.cases_zero, firstOldRead, Fin.val_zero, if_true, he, hd,
      (Training.rowZ_apply ξ ξ x).1]
  | succ j =>
    have hj := j.isLt
    have h := first_fresh_hat Pₗ Kₗ Fin.elim0 (lag_tape_regular N ξ t hφ) (firstForwardSlot j)
      (lag_opposites N ξ t false j).1 z
    simp only [firstOldRead, Fin.val_succ, Nat.succ_ne_zero, if_false, Nat.add_sub_cancel,
      eg, dif_pos (by omega : Dₗ+j.val < Dₗ+Kₗ), lagHCoef, Fin.cases_succ]
    exact h

/-- A linear form of the innovation vector has its one-dimensional Gaussian variance. -/
private lemma lag_gauss_avg {s : ℕ} (h : Fin s → ℝ) (g : ℝ → ℝ) (hg : Measurable g) :
    (∫ z, g (dotProduct h z) ∂stdPi s) = Limits.gaussAvg g (dotProduct h h).toNNReal := by
  have hm : Measurable (fun z => dotProduct h z) := by unfold dotProduct; fun_prop
  have he : (stdPi s).map (fun z => dotProduct h z) = gaussianReal 0 (dotProduct h h).toNNReal := by
    simpa only [dotProduct, stdPi, mul_one, one_pow, one_mul, pow_two, mul_comm] using (Limits.map_row_gaussian 1 h)
  change _ = ∫ x, g x ∂gaussianReal 0 (dotProduct h h).toNNReal
  rw [← he, integral_map hm.aemeasurable hg.aestronglyMeasurable]

/-- Each fresh forward hat has the variance of its input features. -/
private lemma lag_forward_variance (hφ : Smooth N.act) (l : Layer k) :
    dotProduct (lagHCoef N ξ t l) (lagHCoef N ξ t l) = featureCov N.act l.val ξ ξ := by
  induction l using Fin.induction with
  | zero => exact first_seed_gram (k := k) ξ 0 0
  | succ j ih =>
    let f := firstForwardSlot j
    let h := lagHCoef N ξ t j.castSucc
    have he := first_hat_gram Pₗ Kₗ Fin.elim0 (lag_tape_regular N ξ t hφ) f f
    simp only [and_self, ite_true] at he
    have hx (z) : Iₗ f z = N.act (dotProduct h z) :=
      (lag_inputs N ξ t false j z).1.trans (congrArg N.act (lag_forward_hat N ξ t hφ j.castSucc z))
    change dotProduct (Cₗ f) (Cₗ f) = gaussianPair (featureCov N.act j.val) N.act ξ ξ
    rw [he, jet_diag_pair _ _ hφ.1.continuous]
    simp only [hx, ← pow_two]
    have hm := lag_gauss_avg h (fun x => N.act x ^ 2) (hφ.1.continuous.measurable.pow_const 2)
    simpa only [show dotProduct h h = featureCov N.act j.val ξ ξ from ih] using hm

/-- The forward hat is perpendicular to both centered transpose hats. -/
private lemma lag_forward_perp (hφ : Smooth N.act) (l : Layer k) (j : Fin k) (lane : Bool) :
    dotProduct (lagHCoef N ξ t l) (Cₗ (lagRevSlot lane j)) = 0 := by
  cases l using Fin.cases with
  | zero =>
    simp only [lagHCoef, Fin.cases_zero, firstSeedCoef, dotProduct, Fin.sum_univ_add, Fin.append_left,
      Fin.append_right, first_hat_seed, Pi.zero_apply, mul_zero, zero_mul, Finset.sum_const_zero, zero_add]
  | succ u =>
    change dotProduct (Cₗ (firstForwardSlot u)) _ = 0
    rw [first_hat_gram Pₗ Kₗ Fin.elim0 (lag_tape_regular N ξ t hφ)]
    have hf : (Pₗ).tr (firstForwardSlot u) = false := by simp [lagTape, firstForwardSlot, firstOp_forward]
    simp only [hf, (lag_reverse_slot N ξ t lane j).2.1, Bool.false_eq_true, and_false, if_false]

/-- The uncentered transpose has a multiple of the forward feature determined by its radial Gram. -/
private lemma lag_back_continues (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hV : ∀ i : Layer k, 0 < featureCov N.act i.val ξ ξ) (lane : Bool) (j : Fin k)
    (hl : j.castSucc < (lagLane t lane).layer) (v : ℝ)
    (hv : lagIncoming N ξ (lagLane t lane) j.castSucc v) (z : Fin (Dₗ+Kₗ) → ℝ) :
    Bₗ lane j.castSucc z =
      (dotProduct (Cₗ (lagRevSlot lane j)) z + v * N.act (Hₗ j.castSucc z)) * deriv N.act (Hₗ j.castSucc z) := by
  let f := firstForwardSlot j
  let s := lagRevSlot lane j
  have hj := j.isLt
  have hfs : f < s := by
    rw [Fin.lt_def]
    cases lane <;> simp only [f, s, lagRevSlot, lagEnd, firstForwardSlot, Bool.false_eq_true, ↓reduceIte] <;> omega
  have h := first_reused_hat Pₗ Kₗ Fin.elim0 (lag_tape_regular N ξ t hφ) s f hfs
    (lag_opposites N ξ t lane j).2 z
  have hf (y : Fin (Dₗ+Kₗ) → ℝ) : dotProduct (Cₗ f) y = Hₗ j.succ y :=
    (lag_forward_hat N ξ t hφ j.succ y).symm
  have num := lag_unique ((lag_population_grams N ξ t hφ hi j.succ).1 lane) (hv.2 j rfl hl)
  have den := first_hat_gram Pₗ Kₗ Fin.elim0 (lag_tape_regular N ξ t hφ) f f
  simp only [and_self, ite_true] at den
  have hg : (∫ y, Iₗ f y * Iₗ f y ∂stdPi (Dₗ+Kₗ)) = featureCov N.act j.succ.val ξ ξ :=
    den.symm.trans (lag_forward_variance N ξ t hφ j.succ)
  have hb (y : Fin (Dₗ+Kₗ) → ℝ) : Iₗ s y = Bₗ lane j.succ y := (lag_inputs N ξ t lane j y).2
  rw [hg] at h
  have cancel : featureCov N.act j.succ.val ξ ξ * v / featureCov N.act j.succ.val ξ ξ = v := by
    exact mul_div_cancel_left₀ _ (hV j.succ).ne'
  simp only [hf, hb, num, cancel] at h
  rw [show Iₗ f z = N.act (Hₗ j.castSucc z) from (lag_inputs N ξ t lane j z).1] at h
  have hj' : j.castSucc ≠ Fin.last k := (show j.castSucc < Fin.last k from j.isLt).ne
  have slot : eg (Zₗ z) (Dₗ+s.val) = Zₗ z (Fin.natAdd Dₗ s) := by
    rw [eg, dif_pos (Nat.add_lt_add_left s.isLt Dₗ)] <;> rfl
  simp only [lagBackRead, if_neg hl.ne, if_neg hj']
  exact congrArg (· * deriv N.act (Hₗ j.castSucc z)) (slot.trans h)

/-- The transpose hats for the two lanes share the empirical cross moment of their matrix inputs. -/
private lemma lag_hat_cross (hφ : Smooth N.act) (hi : N.param.InitStable) (j : Fin k) {m : ℝ}
    (hm : AtLimit (fun n z => Training.gram (lagTestBack N ξ .overlap j.succ n z)
      (lagTestBack N ξ t j.succ n z)) m) :
    dotProduct (Cₗ (lagRevSlot false j)) (Cₗ (lagRevSlot true j)) = m := by
  have hmeta (s : Bool) := lag_reverse_slot N ξ t s j
  have he (s : Bool) : (Pₗ).matIndex (lagRevSlot s j) = j.castSucc := by
    simp [Program.matIndex, (hmeta s).1]
  rw [first_hat_gram Pₗ Kₗ Fin.elim0 (lag_tape_regular N ξ t hφ),
    if_pos ⟨(he false).trans (he true).symm, (hmeta false).2.1.trans (hmeta true).2.1.symm⟩]
  simp only [(lag_inputs N ξ t false j _).2, (lag_inputs N ξ t true j _).2]
  exact lag_unique (lag_population_grams N ξ t hφ hi j.succ).2 hm

/-- At a seed the reverse innovation is zero, and below it the hat belongs to the transposed matrix. -/
private def lagNoise (lane : Bool) (l : Layer k) : Fin (Dₗ+Kₗ) → ℝ :=
  if l = (lagLane t lane).layer then 0 else
    Fin.lastCases (motive := fun _ => Fin (Dₗ+Kₗ) → ℝ) 0 (fun j => Cₗ (lagRevSlot lane j)) l

/-- Stopping an adjoint preserves orthogonality of its innovation to the preactivation. -/
private lemma lag_noise_perp (hφ : Smooth N.act) (lane : Bool) (l : Layer k) :
    dotProduct (lagHCoef N ξ t l) (lagNoise N ξ t lane l) = 0 := by
  unfold lagNoise
  split
  · simp [dotProduct]
  · cases l using Fin.lastCases with
    | last => simp [dotProduct]
    | cast j => simpa only [Fin.lastCases_castSucc] using lag_forward_perp N ξ t hφ j.castSucc j lane

/-- Except for a stopped preactivation seed, the incoming feature and its hat pass through the same gate. -/
private lemma lag_fitted_back (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hV : ∀ i : Layer k, 0 < featureCov N.act i.val ξ ξ) (lane : Bool) (l : Layer k)
    (hl : l ≤ (lagLane t lane).layer) (v : ℝ) (hv : lagIncoming N ξ (lagLane t lane) l v)
    (hs : l = (lagLane t lane).layer → ∀ x, lagSeedValue N.act (lagLane t lane) x =
      N.act x * deriv N.act x) (z : Fin (Dₗ+Kₗ) → ℝ) :
    Bₗ lane l z = (dotProduct (lagNoise N ξ t lane l) z + v * N.act (Hₗ l z)) * deriv N.act (Hₗ l z) := by
  rcases hl.eq_or_lt with e | h
  · simp only [lagBackRead, lagNoise, if_pos e, hs e, hv.1 e, dotProduct, Pi.zero_apply, zero_mul,
      Finset.sum_const_zero, zero_add, one_mul]
  · cases l using Fin.lastCases with
    | last => exact ((not_lt_of_ge (Fin.le_last _)) h).elim
    | cast j =>
      simpa only [lagNoise, if_neg h.ne, Fin.lastCases_castSucc] using
        lag_back_continues N ξ t hφ hi hV lane j h v hv z

open private orthogonal_pair_integral bp_linear_pl from TensorEngine.Proofs.TP4Class.Analytic.Kernel

/-- Centering kills the linear terms, and the two centered factors retain their input Gram. -/
private lemma lag_normal_integrals {s : ℕ} {φ : ℝ → ℝ} (hφ : Smooth φ)
    (h u v : Fin s → ℝ) (hu : dotProduct h u = 0) (hv : dotProduct h v = 0) (a b : ℝ) :
    let q := dotProduct h h
    let F (c : ℝ) (w : Fin s → ℝ) (z : Fin s → ℝ) :=
      (dotProduct w z + c * φ (dotProduct h z)) * deriv φ (dotProduct h z)
    (∫ z, dotProduct h z * F a u z ∂stdPi s) = a * lagRadial φ q ∧
    (∫ z, F a u z * F b v z ∂stdPi s) =
      Limits.gaussAvg (fun x => deriv φ x ^ 2) q.toNNReal * dotProduct u v +
      a*b * Limits.gaussAvg (fun x => (φ x * deriv φ x)^2) q.toNNReal := by
  dsimp only
  let L := dotProduct h
  let X := fun z => φ (L z)
  let G := fun z => deriv φ (L z)
  obtain ⟨_, _, hd⟩ := hφ.2 (deriv φ) (by simp)
  have hd' : Continuous (deriv φ) := hd.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have hU (w : Fin s → ℝ) : Plx (dotProduct w) := bp_linear_pl w
  have hL : Plx L := hU h
  have hX : Plx X := first_comp_pl hφ (by simp) hL
  have hG : Plx G := first_comp_pl hφ (by simp) hL
  have mean (w : Fin s → ℝ) (hw : dotProduct h w = 0) (g : ℝ → ℝ) (hg : Measurable g) :
      (∫ z, g (L z) * dotProduct w z ∂stdPi s) = 0 :=
    Blocks.integral_mul_perp (K := s) (t := 1) id Function.injective_id (fun _ => h) w (fun _ => hw)
      (fun x => g (x 0)) (hg.comp (measurable_pi_apply 0))
  have rad : (∫ z, L z * (X z * G z) ∂stdPi s) = lagRadial φ (dotProduct h h) := by
    rw [lag_radial_mean hφ]
    exact lag_gauss_avg h _ (measurable_id.mul (hφ.1.continuous.measurable.mul hd'.measurable))
  have mH : (∫ z, (L z * G z) * dotProduct u z ∂stdPi s) = 0 :=
    mean u hu _ (measurable_id.mul hd'.measurable)
  constructor
  · change (∫ z, L z * ((dotProduct u z + a * X z) * G z) ∂stdPi s) = _
    have he (z) : L z * ((dotProduct u z + a * X z) * G z) =
        (L z * G z) * dotProduct u z + a * (L z * (X z * G z)) := by ring
    simp only [he, integral_add (integrable_mul_plx (hL.mul hG) (hU u))
      ((integrable_mul_plx hL (hX.mul hG)).const_mul a), integral_const_mul, mH, zero_add, rad]
  · let U : Matrix (Fin 2) (Fin s) ℝ := fun _ => h
    let V : Matrix (Fin 2) (Fin s) ℝ := ![u,v]
    have hperp : U * V.transpose = 0 := by
      ext i j
      fin_cases j
      · exact hu
      · exact hv
    have huv : (∫ z, dotProduct u z * dotProduct v z ∂stdPi s) = dotProduct u v := by
      have hi (i j : Fin s) : Integrable (fun z : Fin s → ℝ => z i * z j) (stdPi s) :=
        integrable_mul_plx (plx_coord i) (plx_coord j)
      have hsum := Gram.integral_sum_mul_sum u v (fun i (z : Fin s → ℝ) => z i) (fun j z => z j) hi
      simpa only [dotProduct, integral_coord_mul, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq,
        Finset.mem_univ, if_true] using hsum
    have hh := orthogonal_pair_integral U V hperp
      (F := fun y => deriv φ (y 0) ^ 2) (G := fun y => y 0 * y 1)
      ((hd'.measurable.comp (measurable_pi_apply 0)).pow_const 2)
      ((measurable_pi_apply 0).mul (measurable_pi_apply 1))
    change (∫ z, G z ^ 2 * (dotProduct u z * dotProduct v z) ∂stdPi s) =
      (∫ z, G z ^ 2 ∂stdPi s) * ∫ z, dotProduct u z * dotProduct v z ∂stdPi s at hh
    rw [huv, lag_gauss_avg h (fun x => deriv φ x ^ 2) (hd'.measurable.pow_const 2)] at hh
    have mixed (w : Fin s → ℝ) (hw : dotProduct h w = 0) :
        (∫ z, (X z * (G z * G z)) * dotProduct w z ∂stdPi s) = 0 :=
      mean w hw _ (hφ.1.continuous.measurable.mul (hd'.measurable.mul hd'.measurable))
    have hS : (∫ z, (X z * G z)^2 ∂stdPi s) =
        Limits.gaussAvg (fun x => (φ x * deriv φ x)^2) (dotProduct h h).toNNReal :=
      lag_gauss_avg h _ ((hφ.1.continuous.measurable.mul hd'.measurable).pow_const 2)
    have i₀ : Integrable (fun z => G z ^ 2 * (dotProduct u z * dotProduct v z)) (stdPi s) := by
      simpa only [pow_two] using integrable_mul_plx (hG.mul hG) ((hU u).mul (hU v))
    have i₁ (w : Fin s → ℝ) := integrable_mul_plx (hX.mul (hG.mul hG)) (hU w)
    have i₂ : Integrable (fun z => (X z * G z)^2) (stdPi s) := by
      simpa only [pow_two] using integrable_mul_plx (hX.mul hG) (hX.mul hG)
    have expand (z) : ((dotProduct u z + a * X z) * G z) * ((dotProduct v z + b * X z) * G z) =
        G z ^ 2 * (dotProduct u z * dotProduct v z) + b * ((X z * (G z * G z)) * dotProduct u z) +
          a * ((X z * (G z * G z)) * dotProduct v z) + (a*b) * (X z * G z)^2 := by ring
    change (∫ z, ((dotProduct u z + a * X z) * G z) * ((dotProduct v z + b * X z) * G z) ∂stdPi s) = _
    have j₁ : Integrable (fun z => G z ^ 2 * (dotProduct u z * dotProduct v z) +
        b * ((X z * (G z * G z)) * dotProduct u z)) (stdPi s) := i₀.add ((i₁ u).const_mul b)
    have j₂ : Integrable (fun z => G z ^ 2 * (dotProduct u z * dotProduct v z) + b * ((X z * (G z * G z)) * dotProduct u z) +
        a * ((X z * (G z * G z)) * dotProduct v z)) (stdPi s) := j₁.add ((i₁ v).const_mul a)
    simp only [expand, integral_add j₂ (i₂.const_mul (a*b)), integral_add j₁ ((i₁ v).const_mul a),
      integral_add i₀ ((i₁ u).const_mul b), integral_const_mul, mixed u hu, mixed v hv,
      mul_zero, add_zero, hh, hS]

end FrozenProjection

/-- Conditional Gaussian regression for one layer of the two stopped initialization adjoints. -/
private theorem lag_frozen_projection (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ : Input d) (hV : ∀ i : Layer k, 0 < featureCov N.act i.val ξ ξ) (t : LagTest k)
    (l : Layer k) (hl : l ≤ t.layer) (b : ℝ) (hb : lagIncoming N ξ t l b) :
    let V (i : Layer k) := featureCov N.act i.val ξ ξ
    let R (i : Layer k) := lagRadial N.act (V i)
    let A := Limits.gaussAvg (fun x => deriv N.act x ^ 2) (V l).toNNReal
    let S (i : Layer k) := Limits.gaussAvg (fun x => (N.act x * deriv N.act x) ^ 2) (V i).toNNReal
    let radial := match t with | .diagonal _ .pre => V t.layer | _ => R t.layer
    let terminal := match t with | .diagonal _ .pre => R t.layer | _ => S t.layer
    let gram (i : Layer k) : Statistic k d := fun n z =>
      Training.gram (lagTestBack N ξ .overlap i n z) (lagTestBack N ξ t i n z)
    lagRadialLimit N ξ t l (if l = t.layer then radial else b * R l) ∧
      ∀ a m : ℝ, lagIncoming N ξ .overlap l a →
        (∀ u : Fin k, l = u.castSucc → l < t.layer → AtLimit (gram u.succ) m) →
        AtLimit (gram l) (if l = t.layer then a * terminal else A * m + a * b * S l) := by
  classical
  intro V R A S radial terminal gram
  let h := lagHCoef N ξ t l
  let u := lagNoise N ξ t
  let Z := (lagTape N ξ t).limitRow 0 1 (3*k) Fin.elim0
  let Y (lane : Bool) (z : Fin (d+1+3*k) → ℝ) := lagBackRead N ξ t lane l (Z z)
  let μ := stdPi (d+1+3*k)
  let F (lane : Bool) (v : ℝ) (z : Fin (d+1+3*k) → ℝ) :=
    (dotProduct (u lane l) z + v * N.act (dotProduct h z)) * deriv N.act (dotProduct h z)
  have hvar : dotProduct h h = V l := lag_forward_variance N ξ t hφ l
  have hH (z) : firstOldRead ξ l (Z z) = dotProduct h z := lag_forward_hat N ξ t hφ l z
  have hB := lag_population_grams N ξ t hφ hi l
  have radlim (lane : Bool) : lagRadialLimit N ξ (lagLane t lane) l (∫ z, dotProduct h z * Y lane z ∂μ) := by
    have hr := hB.1 lane
    change lagRadialLimit N ξ (lagLane t lane) l (∫ z, firstOldRead ξ l (Z z) * Y lane z ∂μ) at hr
    simpa only [hH] using hr
  have pairlim : AtLimit (gram l) (∫ z, Y false z * Y true z ∂μ) := hB.2
  have fit (lane : Bool) (v : ℝ) (hlane : l ≤ (lagLane t lane).layer)
      (hin : lagIncoming N ξ (lagLane t lane) l v)
      (seed : l = (lagLane t lane).layer → ∀ x, lagSeedValue N.act (lagLane t lane) x =
        N.act x * deriv N.act x) : ∀ z, Y lane z = F lane v z := by
    intro z
    have he := lag_fitted_back N ξ t hφ hi hV lane l hlane v hin seed z
    change Y lane z = (dotProduct (u lane l) z + v * N.act (firstOldRead ξ l (Z z))) *
      deriv N.act (firstOldRead ξ l (Z z)) at he
    simpa only [hH] using he
  have overlapFit (a : ℝ) (ha : lagIncoming N ξ .overlap l a) : ∀ z, Y false z = F false a z :=
    fit false a (Fin.le_last _) ha (fun _ _ => rfl)
  have moments (lane : Bool) (v : ℝ) :
      (∫ z, dotProduct h z * F lane v z ∂μ) = v * R l := by
    have ho := lag_noise_perp N ξ t hφ lane l
    simpa only [hvar] using (lag_normal_integrals hφ h (u lane l) (u lane l) ho ho v v).1
  have general (seed : l = t.layer → ∀ x, lagSeedValue N.act t x = N.act x * deriv N.act x) :
      lagRadialLimit N ξ t l (b * R l) ∧
      ∀ a m : ℝ, lagIncoming N ξ .overlap l a →
        (∀ j : Fin k, l = j.castSucc → l < t.layer → AtLimit (gram j.succ) m) →
        AtLimit (gram l) (A * (if l = t.layer then 0 else m) + a*b*S l) := by
    have ht := fit true b hl hb seed
    constructor
    · simpa only [ht, moments true b, lagLane, ↓reduceIte] using radlim true
    · intro a m ha hm
      have hdot : dotProduct (u false l) (u true l) = (if l = t.layer then 0 else m) := by
        rcases hl.eq_or_lt with e | hlt
        · simp [u, lagNoise, lagLane, e, dotProduct]
        · rw [if_neg hlt.ne]
          cases l using Fin.lastCases with
          | last => exact ((not_lt_of_ge (Fin.le_last _)) hlt).elim
          | cast j =>
            have hj : j.castSucc ≠ Fin.last k := (show j.castSucc < Fin.last k from j.isLt).ne
            simpa only [u, lagNoise, lagLane, Bool.false_eq_true, ↓reduceIte,
              if_neg (show j.castSucc ≠ (LagTest.overlap : LagTest k).layer from hj), if_neg hj,
              if_neg hlt.ne, Fin.lastCases_castSucc] using
              (lag_hat_cross N ξ t hφ hi j (hm j rfl hlt))
      have he := (lag_normal_integrals hφ h (u false l) (u true l)
        (lag_noise_perp N ξ t hφ false l) (lag_noise_perp N ξ t hφ true l) a b).2
      change (∫ z, F false a z * F true b z ∂μ) = _ at he
      rw [hvar, hdot] at he
      simpa only [overlapFit a ha, ht, he] using pairlim
  by_cases e : l = t.layer
  · have hbone := hb.1 e
    simp only [if_pos e]
    have post (hr : radial = R l) (hs : terminal = S l)
        (seed : ∀ x, lagSeedValue N.act t x = N.act x * deriv N.act x) :
        lagRadialLimit N ξ t l radial ∧ ∀ a m : ℝ, lagIncoming N ξ .overlap l a →
          (∀ j : Fin k, l = j.castSucc → l < t.layer → AtLimit (gram j.succ) m) →
          AtLimit (gram l) (a * terminal) := by
      obtain ⟨h₁, h₂⟩ := general (fun _ => seed)
      refine ⟨by simpa only [hr, hbone, one_mul] using h₁, fun a m ha hm => ?_⟩
      simpa only [hs, if_pos e, hbone, mul_zero, zero_add, mul_one] using h₂ a m ha hm
    cases t with
    | overlap => exact post (congrArg R e.symm) (congrArg S e.symm) (fun _ => rfl)
    | diagonal j kind =>
      cases kind with
      | post => exact post (congrArg R e.symm) (congrArg S e.symm) (fun _ => rfl)
      | pre =>
        have hy (z) : Y true z = dotProduct h z := by
          simpa only [Y, lagBackRead, lagLane, if_true, if_pos e, lagSeedValue] using hH z
        have hh : (∫ z, dotProduct h z * dotProduct h z ∂μ) = V l := by
          have he := lag_gauss_avg h (fun x => x^2) (measurable_id.pow_const 2)
          rw [hvar] at he
          change (∫ z, dotProduct h z ^ 2 ∂μ) = ∫ x, x ^ 2 ∂gaussianReal 0 (V l).toNNReal at he
          rw [integral_sq_gaussianReal_zero, Real.coe_toNNReal _ (hV l).le] at he
          simpa only [pow_two] using he
        have hr : radial = V l := congrArg V e.symm
        have hterminal : terminal = R l := congrArg R e.symm
        constructor
        · rw [hr]
          simpa only [hy, hh, lagLane, ↓reduceIte] using radlim true
        · intro a m ha _
          rw [hterminal]
          have he (z) : Y false z * Y true z = dotProduct h z * F false a z := by rw [hy, overlapFit a ha, mul_comm]
          simpa only [he, moments false a] using pairlim
  · obtain ⟨hr, hm⟩ := general (fun he => (e he).elim)
    simpa only [if_neg e] using And.intro hr hm

/-- Iterating the one-layer regression recovers the two distinct products of radial slopes. -/
private theorem lag_frozen_regression (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ : Input d) (hV : ∀ i : Layer k, 0 < featureCov N.act i.val ξ ξ)
    (test : LagTest k) (M : Layer k → ℝ)
    (hM : ∀ l, AtLimit (fun n z => Training.gram (lagTestBack N ξ .overlap l n z)
      (lagTestBack N ξ test l n z)) (M l)) :
    let V (i : Layer k) := featureCov N.act i.val ξ ξ
    let R (i : Layer k) := lagRadial N.act (V i)
    let A (i : Layer k) := Limits.gaussAvg (fun x => deriv N.act x ^ 2) (V i).toNNReal
    let S (i : Layer k) := Limits.gaussAvg (fun x => (N.act x * deriv N.act x) ^ 2) (V i).toNNReal
    let j := test.layer
    let radial := match test with | .diagonal _ .pre => V j | _ => R j
    let terminal := match test with | .diagonal _ .pre => R j | _ => S j
    M j = (∏ t ∈ Finset.Ioi j, R t / V t) * terminal ∧
      ∀ l : Fin k, l.castSucc < j → M l.castSucc = A l.castSucc * M l.succ +
        (∏ t ∈ Finset.Ioi l.castSucc, R t / V t) *
          (radial / V j * ∏ t ∈ Finset.Ioo l.castSucc j, R t / V t) * S l.castSucc := by
  classical
  intro V R A S j radial terminal
  let ρ (t : LagTest k) := match t with | .diagonal _ .pre => V t.layer | _ => R t.layer
  let r (l : Layer k) := R l / V l
  have hV' (i : Layer k) : V i ≠ 0 := (hV i).ne'
  let out (t : LagTest k) (l : Layer k) := ρ t / V t.layer * ∏ u ∈ Finset.Ico l t.layer, r u
  have radialLimits (t : LagTest k) (l : Layer k) (hl : l ≤ t.layer) :
      lagRadialLimit N ξ t l (V l * out t l) := by
    have stop : lagRadialLimit N ξ t t.layer (V t.layer * out t t.layer) := by
      have hb : lagIncoming N ξ t t.layer 1 := ⟨fun _ => rfl, fun _ _ h => (lt_irrefl _ h).elim⟩
      have h := (lag_frozen_projection N hφ hi ξ hV t t.layer le_rfl 1 hb).1
      have he : V t.layer * out t t.layer = ρ t := by
        simp only [out, Finset.Ico_self, Finset.prod_empty, mul_one]
        field_simp [hV' t.layer]
      rw [he]
      simp only [↓reduceIte] at h
      cases t <;> (try cases ‹Feature›) <;> exact h
    induction l using Fin.reverseInduction with
    | last =>
      have he := le_antisymm hl (Fin.le_last _)
      rw [he]
      exact stop
    | cast u ih =>
      rcases hl.eq_or_lt with he | hlt
      · rw [he]
        exact stop
      have hnext : u.succ ≤ t.layer := Nat.succ_le_of_lt hlt
      have hb : lagIncoming N ξ t u.castSucc (out t u.succ) := by
        refine ⟨fun e => (hlt.ne e).elim, ?_⟩
        intro v hv _
        have hv' : u = v := Fin.castSucc_injective _ hv
        subst v
        exact ih hnext
      have h := (lag_frozen_projection N hφ hi ξ hV t u.castSucc hlt.le _ hb).1
      have hset : Finset.Ico u.castSucc t.layer = insert u.castSucc (Finset.Ico u.succ t.layer) := by
        ext x
        simp only [Finset.mem_Ico, Finset.mem_insert, Fin.ext_iff]
        change (u.val ≤ x.val ∧ x.val < t.layer.val) ↔
          x.val = u.val ∨ (u.val + 1 ≤ x.val ∧ x.val < t.layer.val)
        change u.val < t.layer.val at hlt
        omega
      have hout : u.castSucc ∉ Finset.Ico u.succ t.layer :=
        fun e => (Nat.not_succ_le_self u.val) (Finset.mem_Ico.mp e).1
      have he : V u.castSucc * out t u.castSucc = out t u.succ * R u.castSucc := by
        simp only [out, hset, Finset.prod_insert hout, r]
        field_simp [hV' u.castSucc, hV' t.layer]
      rw [he]
      simpa only [if_neg hlt.ne] using h
  let frozen (l : Layer k) := ∏ u ∈ Finset.Ioi l, r u
  have hF (l : Layer k) : lagIncoming N ξ .overlap l (frozen l) := by
    constructor
    · intro hl
      change l = Fin.last k at hl
      subst l
      have hempty : Finset.Ioi (Fin.last k) = ∅ := by
        ext x
        simp [not_lt_of_ge (Fin.le_last x)]
      simp [frozen, hempty]
    · intro u he _
      subst l
      have hset : Finset.Ioi u.castSucc = insert (Fin.last k) (Finset.Ico u.succ (Fin.last k)) := by
        ext x
        simp only [Finset.mem_Ioi, Finset.mem_insert, Finset.mem_Ico, Fin.ext_iff]
        change u.val < x.val ↔ x.val = k ∨ (u.val + 1 ≤ x.val ∧ x.val < k)
        have hx := x.isLt
        have hu := u.isLt
        omega
      have hout : Fin.last k ∉ Finset.Ico u.succ (Fin.last k) :=
        fun h => (lt_irrefl _) (Finset.mem_Ico.mp h).2
      simpa only [V, out, ρ, LagTest.layer, frozen, hset, Finset.prod_insert hout, r] using
        radialLimits .overlap u.succ (Fin.le_last _)
  have unique {s : Statistic k d} {x y : ℝ} (hx : AtLimit s x) (hy : AtLimit s y) : x = y := by
    letI : IsProbabilityMeasure (widthLaw k d) := by
      unfold widthLaw
      infer_instance
    obtain ⟨z, hz, hz'⟩ := (hx.and hy).exists
    exact tendsto_nhds_unique hz hz'
  constructor
  · have hb : lagIncoming N ξ test j 1 := ⟨fun _ => rfl, fun _ _ h => (lt_irrefl _ h).elim⟩
    have h := (lag_frozen_projection N hφ hi ξ hV test j le_rfl 1 hb).2 (frozen j) 0 (hF j)
      (fun _ _ h => (lt_irrefl _ h).elim)
    rw [if_pos (show j = test.layer from rfl)] at h
    exact unique (hM j) (by cases test <;> (try cases ‹Feature›) <;> exact h)
  · intro l hl
    have hnext : l.succ ≤ test.layer := Nat.succ_le_of_lt hl
    have hb : lagIncoming N ξ test l.castSucc (out test l.succ) := by
      refine ⟨fun e => (hl.ne e).elim, ?_⟩
      intro u he _
      have hu : l = u := Fin.castSucc_injective _ he
      subst u
      exact radialLimits test l.succ hnext
    have hm (u : Fin k) (he : l.castSucc = u.castSucc) (_ : l.castSucc < test.layer) :
        AtLimit (fun n z => Training.gram (lagTestBack N ξ .overlap u.succ n z)
          (lagTestBack N ξ test u.succ n z)) (M l.succ) := by
      have hu : l = u := Fin.castSucc_injective _ he
      subst u
      exact hM l.succ
    have h := (lag_frozen_projection N hφ hi ξ hV test l.castSucc hl.le _ hb).2
      (frozen l.castSucc) (M l.succ) (hF _) hm
    have hset : Finset.Ico l.succ j = Finset.Ioo l.castSucc j := by
      ext x
      simp only [Finset.mem_Ico, Finset.mem_Ioo] <;> rfl
    rw [if_neg (show l.castSucc ≠ test.layer from hl.ne)] at h
    rw [← hset]
    exact unique (hM _) (by cases test <;> (try cases ‹Feature›) <;> exact h)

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
  filter_upwards [smooth_paper, probe_lipschitz, activation_witnesses] with φ hφ hL hw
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
  have hV (l : Layer k) : 0 < V l := featureCov_diag_pos hφ hw.1 ξ hξ l.val
  obtain ⟨hend, hstep⟩ := lag_frozen_regression N hφ hp.1 ξ hV test M hM
  rw [← lag_crossGram_of_regression V R A S M j radial terminal
    (by cases test <;> (try cases ‹Feature›) <;> exact hend)
    (by cases test <;> (try cases ‹Feature›) <;> exact hstep) i hij]
  have h := lag_live_block_variation N hφ hL hp hn ξ test i hij hr (B i)
    (fun a => by simpa only [G, hr, if_true] using hG i a) (M i) (hM i)
  cases test <;> (try cases ‹Feature›) <;> exact h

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

/-- Diagonal motion forces displacement of deterministic positive size [MP:89–128]. -/
theorem lower_of_diagonal (N : Network k d) (hi : InitialStable N) {l kind t}
    (hw : DiagonalWitness N l kind t) : ∃ (u : Routine d) (ξ : Input d),
      Lower (gramChange N kind u t l ξ ξ) ∧
      Lower (fun _ z => Soundness.rms (change N kind u t l ξ z)) := by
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
  have hw₀ (n : ℕ) : widthScale n 0 = 1 := by simp only [widthScale, neg_zero, Real.rpow_zero]
  refine ⟨u, ξ, ⟨|c| / 2, half_pos hcpos, ?_⟩, ?_⟩
  · simpa only [hw₀, mul_one] using hlow
  obtain ⟨B, hB, hinit⟩ := ((hi ξ hx).1 kind l).1
  let D := 2 * B + 1
  have hD : 0 < D := by
    dsimp only [D]
    linarith
  let A := min 1 ((|c| / 2) / D)
  refine ⟨A, lt_min zero_lt_one (div_pos (half_pos hcpos) hD), ?_⟩
  filter_upwards [hlow, hinit] with z hz hi
  filter_upwards [hz, hi] with n hn hb
  let x := vector N kind (state N u t (z n)) l ξ
  let y := vector N kind (initWeights N.param (z n)) l ξ
  change A * widthScale n 0 ≤ |Soundness.rms (x - y)|
  rw [hw₀, mul_one, abs_of_nonneg (Soundness.rms_nonneg _)]
  rcases le_or_gt 1 (Soundness.rms (x - y)) with hlarge | hsmall
  · exact (min_le_left _ _).trans hlarge
  · apply (min_le_right _ _).trans
    apply (div_le_iff₀ hD).2
    have hy : Soundness.rms y ≤ B := (le_abs_self _).trans (by
      simpa only [hw₀, mul_one] using hb)
    calc
      |c| / 2 ≤ |s n (z n)| := hn
      _ ≤ Soundness.rms (x - y) * (2 * Soundness.rms y + Soundness.rms (x - y)) :=
        abs_gram_self_sub_le x y
      _ ≤ Soundness.rms (x - y) * D :=
        mul_le_mul_of_nonneg_left (by dsimp only [D]; linarith only [hy, hsmall]) (Soundness.rms_nonneg _)

/-- The same constant witness satisfies both the starred and the width-uniform lower bounds. -/
theorem moves_of_diagonal (N : Network k d) (hi : InitialStable N) {l kind t} (ht : 0 < t)
    (hw : DiagonalWitness N l kind t) (o : Observable) :
    UniformMoves N kind o l ∧ Moves N kind o l := by
  obtain ⟨u, ξ, hg, hx⟩ := lower_of_diagonal N hi hw
  have lower {s : Statistic k d} (h : Lower s) : UniformLower N s := by
    obtain ⟨A, hA, h⟩ := h
    refine ⟨fun _ => A, h.mono fun _ hz => ⟨hA, ?_⟩⟩
    simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hz
  cases o with
  | displacement => exact ⟨⟨u, t, ht, ξ, lower hx⟩, ⟨u, t, ht, ξ, starLower_of_lower N hx⟩⟩
  | kernel => exact ⟨⟨u, t, ht, ξ, ξ, lower hg⟩, ⟨u, t, ht, ξ, ξ, starLower_of_lower N hg⟩⟩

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

/-- Every tight readout facet activates a positive tangent block at the unit input [MP:766–772]. -/
theorem tangentKernel_unit_pos (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hne : ∃ x, deriv N.act x ≠ 0) (hf : N.param.ReadoutTight) :
    0 < tangentKernel N (fun _ => 1) (fun _ => 1) := by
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

/-- A surviving positive diagonal on the tangent face changes the logit [MP:766–772]. -/
theorem positive_r_nontrivial (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hne : ∃ x, deriv N.act x ≠ 0)
    (hp : N.param.Pseudostable) (hr : 0 < N.param.r) (hf : N.param.ReadoutTight) : Nontrivial N := by
  let ξ : Input d := fun _ => 1
  have hdiag : 0 < tangentKernel N ξ ξ := tangentKernel_unit_pos N hφ hne hf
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
