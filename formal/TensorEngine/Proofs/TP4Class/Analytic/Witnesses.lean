import TensorEngine.Proofs.TP4Class.Analytic.FirstStep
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

/-- Positive two-step energy and frozen-overlap variations beyond A6 [MP:292–296]. -/
theorem lag_variation (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, ∀ test : LagTest k, prefixRate p test.layer = 0 → ∃ (ξ : Input d) (a c : ℝ),
      ξ ≠ 0 ∧ 0 < a ∧ 0 < c ∧ 0 < featureCov φ (k + 1) ξ ξ ∧
        AtLimit (lagChange (model p d φ) ξ a test 1) 0 ∧
        AtLimit (lagChange (model p d φ) ξ a test 2) c := by
  sorry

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
