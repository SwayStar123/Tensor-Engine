import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.PSeries
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Learning
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Operator

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

open private RowExpr.congr RowExpr.mul RowExpr.activation MuSample.n MuSample.c MuSample.z
  MuEdge.layer MuEdge.output from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- The uniform family passes the exponent tests with hidden radii s and readout radius zero. -/
private theorem uniform_bounds {s : ℝ} (hs : 0 ≤ s) (hs' : s ≤ 1/2) :
    let q := AbcdParam.uniform (H+1) s
    q.InitStable ∧ q.InitFaithful ∧ q.TrainBounds ∧ q.ActiveOutput ∧ q.r = s ∧
      (∀ i : Fin (H+1), q.radius i.castSucc = s) ∧ q.radius (Fin.last (H+1)) = 0 := by
  intro q
  obtain ⟨hi, hg, hhid, hlast, hout⟩ := uniform_self (H := H) s hs hs'
  have hr : q.r = s := le_antisymm
    ((Finset.inf'_le (fun i : Fin (H+1) => q.radius i.castSucc) (Finset.mem_univ 0)).trans_eq (hhid 0))
    ((Finset.le_inf'_iff _ _).2 fun i _ => (hhid i).ge)
  have hbc : q.b (Fin.last (H+1)) ≤ q.c (Fin.last (H+1)) := by
    simp only [q, AbcdParam.uniform, ↓reduceIte]
    linarith
  refine ⟨hi, hg, ⟨fun i => ?_, by rw [hout, hr]; linarith, hbc⟩, Or.inl hlast, hr, hhid, hlast⟩
  refine Fin.lastCases ?_ (fun j => ?_) i
  · exact hlast.ge
  · exact hs.trans (hhid j).ge

/-- The masked downhill readout response includes the optimizer used by the execution. -/
private def readoutResponse (x : ℝ) : ℝ := -E.Q (Fin.last (H+1)) 0 (fun _ => -x)

/-- On a masked example the output step splits exactly into two empirical pairings. -/
private theorem probe_output_split (hg : p.InitFaithful) (ho : p.outInit = 1) (a : Fin B)
    (η : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a =
      E.probeLayerPair p a (Fin.last H) true id η n z +
        (η * (n : ℝ) ^ (-p.radius (Fin.last (H+1)))) *
          E.probeLayerPair p a (Fin.last H) false E.readoutResponse η n z := by
  let o := Fin.last (H+1)
  let S := singleProbe a η
  let W := initial p z
  let W' := E.weights p S 1 z
  let x (i : Fin n) := E.feature true (Fin.last H) W i a
  let y (i : Fin n) := E.feature true (Fin.last H) W' i a
  let D (i : Fin n) := z.1 i (Fin.last d)
  let A := η * (n : ℝ) ^ (-p.radius o)
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hw (i : Fin n) : W (.output i) = (n : ℝ)⁻¹ * D i := by
    change (n : ℝ) ^ (-p.outInit) * D i = _
    rw [ho, Real.rpow_neg_one]
  have hQ (i : Fin n) :
      rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => W) (.output i) =
        E.Q o 0 (fun _ => -x i) := by
    change E.Q o 0 _ = E.Q o 0 _
    congr 1
    funext u
    simp [optimizerInput, Edge.layer, hg.2, routine, S, singleProbe, ite_mul, jacobian, x, feature]
  have hexp : -(p.a o + p.c o) = -p.radius o + (-1) := by
    have hne : o.val ≠ 0 := Nat.succ_ne_zero H
    rw [AbcdParam.radius, if_neg hne]
    ring
  have hw' (i : Fin n) :
      W' (.output i) = (n : ℝ)⁻¹ * D i + A * (n : ℝ)⁻¹ * E.readoutResponse (x i) := by
    change (1-0) * W (.output i) -
      η * (n : ℝ) ^ (-(p.a o + p.c o)) *
        rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => W) (.output i) / 1 = _
    rw [hw, hQ, hexp, Real.rpow_add hn', Real.rpow_neg_one]
    dsimp only [A, readoutResponse, o]
    ring
  have hf₁ : E.f p S 1 z a = ∑ i, W' (.output i) * y i := by
    simp only [f, logits, Ops.linear_apply, mul_one, y, feature, if_true, W'] <;> rfl
  have hf₀ : E.f p S 0 z a = ∑ i, W (.output i) * x i := by
    simp only [f, logits, Ops.linear_apply, mul_one, x, feature, if_true, W,
      weights, trained, history] <;> rfl
  rw [hf₁, hf₀]
  simp only [probeLayerPair, if_pos rfl, Bool.false_eq_true, if_false, if_true]
  change (∑ i, W' (.output i) * y i) - (∑ i, W (.output i) * x i) =
    (∑ i, D i * (y i - x i)) / n + A * ((∑ i, E.readoutResponse (x i) * y i) / n)
  rw [← Finset.sum_sub_distrib, Finset.sum_div, Finset.sum_div, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [hw', hw, div_eq_mul_inv, div_eq_mul_inv]
  ring

/-- A finite hidden prefix attains its minimum radius. -/
private theorem exists_zero_hidden_radius (hr : p.r = 0) :
    ∃ j : Fin (H+1), p.radius j.castSucc = 0 := by
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    (fun i : Fin (H+1) => p.radius i.castSucc)
  exact ⟨j, hj.symm.trans hr⟩

/-- The one-step logit has a positive large-rate coefficient on a masked nonzero example. -/
theorem one_step_output_power (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) :
    ∃ F : ℝ → ℝ, ∃ c : ℝ, 0 < c ∧
      (∀ η : ℝ, 0 < η → Vanishes (fun n z =>
        E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η)) ∧
      Tendsto (fun η => F η / η ^ (featurePower p δ +
        (if p.radius (Fin.last (H+1)) = 0 then 1 else 0))) atTop (𝓝 c) := by
  let o := Fin.last (H+1)
  let l := Fin.last H
  have ho : p.outInit = 1 := by
    rcases hn with hout | hout
    · have hne : o.val ≠ 0 := Nat.succ_ne_zero H
      change p.radius o = 0 at hout
      rw [AbcdParam.radius, if_neg hne] at hout
      have hlo : 1 ≤ p.outInit := by simpa only [hr, add_zero] using hb.2.1
      change p.a o + p.b o = 1
      change 1 ≤ p.a o + p.b o at hlo
      have hbc : p.b o ≤ p.c o := hb.2.2
      linarith only [hlo, hout, hbc]
    · simpa only [hr, add_zero] using hout
  obtain ⟨j, hj⟩ := exists_zero_hidden_radius p hr
  obtain ⟨R, _, hpairs, _⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l
    ⟨j, Fin.le_last j, hj⟩
  have hpow : probePower p δ l = featurePower p δ := by
    simp only [l, probePower, featurePower, Fin.le_last, true_and, Fin.val_last]
  have hq : Blocks.PLx (fun u : Rows 1 => E.readoutResponse (u 0)) := by
    have hneg : Blocks.PLx (fun u : Rows 1 => -u 0) := by
      simpa only [neg_one_mul] using (Blocks.PLx.coord (0 : Fin 1)).const_mul (-1)
    have h := Blocks.PLx.comp_pl (s := fun (_ : Fin 1) (u : Rows 1) => -u 0)
      (E.optimizer.regular o 0) (fun _ => hneg)
    simpa only [readoutResponse, neg_one_mul, o] using h.const_mul (-1)
  have hqpos {x : ℝ} (hx : 0 < x) : 0 < E.readoutResponse x :=
    neg_pos.mpr (sign_eq_neg_one_iff.mp ((E.optimizer.first o (-x)).trans (sign_neg (neg_lt_zero.mpr hx))))
  have hqzero : E.readoutResponse 0 = 0 := by
    have h := E.optimizer.first o 0
    rw [sign_zero, sign_eq_zero_iff] at h
    change -E.Q o 0 (fun _ => -(0 : ℝ)) = 0
    rw [neg_zero, h, neg_zero]
  have hcont : Continuous E.readoutResponse := by
    obtain ⟨_, _, hqcont⟩ := hq
    exact hqcont.continuous.comp (show Continuous (fun x : ℝ => fun _ : Fin 1 => x) by fun_prop)
  obtain ⟨hU, U, hUw, hUr⟩ := hpairs true id (Blocks.PLx.coord 0)
  obtain ⟨hV, V, hVw, hVr⟩ := hpairs false E.readoutResponse hq
  have hcu := E.probe_pair_pos R δ hδ true id continuous_id (fun _ h => h) (fun _ h => h) hU
  have hcv := E.probe_pair_pos R δ hδ false E.readoutResponse hcont
    (fun x hx => by
      rcases hx.eq_or_lt with rfl | h
      · exact hqzero.ge
      · exact (hqpos h).le) (fun _ hx => hqpos hx) hV
  rw [hpow] at hUr hVr
  let F (η : ℝ) := U η + (if p.radius o = 0 then η else 0) * V η
  have hwidth (η : ℝ) (hη : 0 < η) : Vanishes (fun _ z =>
      E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η) := by
    have hgN : Tendsto (fun n : ℕ => η * (n : ℝ) ^ (-p.radius o)) atTop
        (𝓝 (if p.radius o = 0 then η else 0)) := by
      by_cases hz : p.radius o = 0
      · simp only [hz, if_true, neg_zero, Real.rpow_zero, mul_one]
        exact tendsto_const_nhds
      · have hpos := lt_of_le_of_ne (hb.1 o) (Ne.symm hz)
        have h := ((tendsto_rpow_neg_atTop hpos).comp tendsto_natCast_atTop_atTop).const_mul η
        rw [mul_zero] at h
        rw [if_neg hz]
        exact h
    filter_upwards [tends_of_vanishes_sub (hUw η hη), tends_of_vanishes_sub (hVw η hη)]
      with z hu hv
    have hsum := hu.add (hgN.mul hv)
    have hlim : Tendsto (fun n => E.f p (singleProbe a η) 1 (z n) a -
          E.f p (singleProbe a η) 0 (z n) a) atTop (𝓝 (F η)) := by
      refine hsum.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn'
      exact (E.probe_output_split p hg ho a η hn' (z n)).symm
    simpa only [sub_self] using hlim.sub_const (F η)
  by_cases hz : p.radius (Fin.last (H+1)) = 0
  · refine ⟨F, _, hcv, hwidth, ?_⟩
    have hinv : Tendsto (fun η : ℝ => η⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero
    have hlim := (hUr.mul hinv).add hVr
    simp only [mul_zero, zero_add] at hlim
    refine hlim.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    simp only [F, o, if_pos hz, Real.rpow_add_one hη.ne']
    field_simp [hη.ne', (Real.rpow_pos_of_pos hη (featurePower p δ)).ne'] <;> ring
  · refine ⟨F, _, hcu, hwidth, ?_⟩
    simpa only [F, o, if_neg hz, zero_mul, add_zero] using hUr

/- [TP4b:3196–3198] "Let $e_{l}=s_{\sigma},$ where $\sigma=\sum_{\ell=1}^{l}\ind(r_{\ell}=0)$ is the partial count"
  [TP4b:3229] "$\ket{x_{1}^{L}}$ scales like $\eta^{e_{L}\delta}$"
  Here L = 2, δ = 2 and only r₁ = 0, so the printed power of the logit step is δ e_L = 2. -/
/-- Squared-ReLU-like activations give logit power four with one active matrix below an inactive one. -/
theorem inactive_layer_power (E : Experiment 1 d B) (hδ : ReluAsymptote E.φ 2)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) :
    let q : AbcdParam 2 := ⟨![0, 0, 1], ![0, 1/2, 0], ![0, 2, 1], 1⟩
    q.InitStable ∧ q.InitFaithful ∧ q.TrainBounds ∧ q.ActiveOutput ∧
      q.radius 0 = 0 ∧ q.radius 1 = 1 ∧ q.radius 2 = 1 ∧
      ∃ F : ℝ → ℝ, ∃ c : ℝ, 0 < c ∧
        (∀ η : ℝ, 0 < η → Vanishes (fun _ z =>
          E.f q (singleProbe a η) 1 z a - E.f q (singleProbe a η) 0 z a - F η)) ∧
        Tendsto (fun η => F η / η ^ (4 : ℝ)) atTop (𝓝 c) := by
  intro q
  have h0 : q.radius 0 = 0 := by norm_num [q, AbcdParam.radius]
  have h1 : q.radius 1 = 1 := by norm_num [q, AbcdParam.radius]
  have h2 : q.radius 2 = 1 := by norm_num [q, AbcdParam.radius]
  have hout : q.outInit = 1 := by norm_num [q, AbcdParam.outInit, Fin.last]
  have hr : q.r = 0 := by
    refine le_antisymm ((Finset.inf'_le _ (Finset.mem_univ (0 : Fin 2))).trans_eq h0)
      ((Finset.le_inf'_iff _ _).2 fun i _ => ?_)
    fin_cases i
    · exact h0.ge
    · exact h1.ge.trans' zero_le_one
  have hi : q.InitStable := ⟨fun i => by fin_cases i <;> norm_num [q, Fin.castSucc],
    by rw [hout]; norm_num⟩
  have hg : q.InitFaithful := ⟨fun i => by rw [hout]; fin_cases i <;> norm_num [q, Fin.castSucc],
    by norm_num [q, Fin.last]⟩
  have hb : q.TrainBounds := ⟨fun i => by fin_cases i <;> norm_num [q, AbcdParam.radius],
    by rw [hout, hr]; norm_num, by norm_num [q, Fin.last]⟩
  have hn : q.ActiveOutput := Or.inr (by rw [hout, hr, add_zero])
  have hpow : featurePower q 2 + (if q.radius (Fin.last (1+1)) = 0 then 1 else 0) = 4 := by
    rw [show Fin.last (1+1) = 2 from rfl, h2, if_neg one_ne_zero, add_zero]
    norm_num [q, featurePower, AbcdParam.radius, Fin.sum_univ_succ, Fin.castSucc, Fin.succ]
  obtain ⟨F, c, hc, hF, hlim⟩ := E.one_step_output_power q hi hg hb hn hr 2 hδ a ha
  rw [hpow] at hlim
  exact ⟨hi, hg, hb, hn, h0, h1, h2, F, c, hc, hF, hlim⟩

/-- A response linear in the rate has large-rate power one. -/
private theorem linear_large_rate_power {F : ℝ → ℝ} {s c k : ℝ} (hc : 0 < c)
    (hlinear : ∀ η : ℝ, 0 < η → F η = η * k)
    (hlim : Tendsto (fun η => F η / η ^ s) atTop (𝓝 c)) : s = 1 := by
  have htwo : (0 : ℝ) < 2 := by norm_num
  have hscale : Tendsto (fun η : ℝ => 2 * η) atTop atTop :=
    Tendsto.const_mul_atTop htwo tendsto_id
  have hscaled : Tendsto (fun η : ℝ => F (2 * η) / (2 * η) ^ s) atTop (𝓝 c) :=
    hlim.comp hscale
  have hrescaled : Tendsto (fun η : ℝ => F (2 * η) / (2 * η) ^ s) atTop
      (𝓝 (((2 : ℝ) / 2 ^ s) * c)) := by
    refine (hlim.const_mul ((2 : ℝ) / 2 ^ s)).congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    change (2 : ℝ) / 2 ^ s * (F η / η ^ s) = F (2 * η) / (2 * η) ^ s
    rw [hlinear η hη, hlinear (2 * η) (mul_pos htwo hη),
      Real.mul_rpow htwo.le hη.le, div_mul_div_comm, mul_assoc]
  have heq : (2 : ℝ) / 2 ^ s * c = c := tendsto_nhds_unique hrescaled hscaled
  have hratio : (2 : ℝ) / 2 ^ s = 1 :=
    mul_right_cancel₀ hc.ne' (heq.trans (one_mul c).symm)
  have hpower : (2 : ℝ) = 2 ^ s := by
    simpa only [one_mul] using (div_eq_iff (Real.rpow_pos_of_pos htwo s).ne').mp hratio
  exact (Real.strictMono_rpow_of_base_gt_one (by norm_num : (1 : ℝ) < 2)).injective
    (by simpa only [Real.rpow_one] using hpower.symm)

/-- Large-step growth with exponent different from one excludes the operator [TP4b:3236–3258]. -/
theorem nonresonant_exclusion (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (h : ¬ E.Resonant p) : ¬ E.OperatorRegime p := by
  intro hop
  obtain ⟨δ, hδ⟩ := E.activation.asymptote
  obtain ⟨a, j, hj⟩ := E.nonzero
  obtain ⟨F, c, hc, hF, hlim⟩ :=
    E.one_step_output_power p hi hg hb hn hr δ hδ a ⟨j, hj⟩
  obtain ⟨k, hlinear⟩ := E.operator_first_step_linear p hop a hF
  have hs := linear_large_rate_power hc hlinear hlim
  by_cases hout : p.radius (Fin.last (H+1)) = 0
  · obtain ⟨i, hi₀⟩ := exists_zero_hidden_radius p hr
    let v : Fin (H+1) → ℝ := fun m =>
      if p.radius m.castSucc = 0 then δ ^ (H + 1 - m.val) else 0
    have hv (m : Fin (H+1)) : 0 ≤ v m := by
      dsimp [v]
      split
      · exact pow_nonneg hδ.1.le _
      · exact le_rfl
    have hvi : 0 < v i := by
      simpa only [v, if_pos hi₀] using pow_pos hδ.1 (H + 1 - i.val)
    have hle : v i ≤ ∑ m, v m :=
      Finset.single_le_sum (fun m _ => hv m) (Finset.mem_univ i)
    have hpos : 0 < featurePower p δ := hvi.trans_le hle
    have hsum : featurePower p δ + 1 = 1 := by simpa only [if_pos hout] using hs
    linarith
  · exact h ⟨hout, δ, hδ, by simpa only [if_neg hout, add_zero] using hs⟩

/-- The readout and transported feature terms are the two possible active terms [thm:nontrivial]. -/
theorem nontrivial_iff (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    E.Nontrivial p ↔ p.ActiveOutput := by
  constructor
  · rintro ⟨S, t, h⟩
    by_contra ho
    exact h (E.inactive_logit_decay p hi hg hb ho S t)
  · intro ha
    rcases p.exponent_dichotomy hb with hr | hr
    · obtain ⟨δ, hδ⟩ := E.activation.asymptote
      obtain ⟨a, j, hj⟩ := E.nonzero
      obtain ⟨F, c, hc, hF, hlim⟩ := E.one_step_output_power p hi hg hb ha hr δ hδ a ⟨j, hj⟩
      obtain ⟨η, hη, hratio⟩ := ((eventually_gt_atTop (0 : ℝ)).and
        (hlim.eventually (Ioi_mem_nhds hc))).exists
      have hne : F η ≠ 0 := by
        intro h
        simp [h] at hratio
      exact E.nontrivial_of_coordinate p (singleProbe a η) a hne (hF η hη)
    · exact E.active_probe_nontrivial p hi hg hb hr ha

/-- The feature-learning branch has deterministic logits on every fixed horizon [item:FLDeterministic]. -/
theorem feature_output_limit (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : p.r = 0) (S : Schedule B) : ∃ y : ℕ → Rows B, y 0 = 0 ∧
      ∀ᵐ z ∂widthLaw H d, ∀ t, Tendsto (fun n => E.f p S t (z n)) atTop (𝓝 (y t)) := by
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A, hA⟩ := Clip.frozen_readouts E.φ E.data (E.routine S) hs 1
  have hZ (n : ℕ) : MeasurePreserving (fun z : (n : ℕ) → Draw H d n => z n)
      (widthLaw H d) (primitiveLaw H (d+1) n) :=
    measurePreserving_eval_infinitePi (fun n => primitiveLaw H (d+1) n) n
  have hout : 1 ≤ p.outInit := by linarith [hb.2.1]
  rcases eq_or_lt_of_le hout with ho | ho
  · let γ (n : ℕ) : Clip.Gains H := fun _ l => (n : ℝ) ^ (-p.radius l)
    let γ₀ : Clip.Gains H := fun _ l => if p.radius l = 0 then 1 else 0
    have hγ (s : ℕ) : Tendsto (fun n => γ n s) atTop (𝓝 (γ₀ s)) := by
      apply tendsto_pi_nhds.2
      intro l
      change Tendsto (fun n : ℕ => (n : ℝ) ^ (-p.radius l)) atTop
        (𝓝 (if p.radius l = 0 then (1 : ℝ) else 0))
      by_cases hz : p.radius l = 0
      · rw [if_pos hz, hz, neg_zero]
        simpa only [Real.rpow_zero] using
          (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
      · have hp : 0 < p.radius l := lt_of_le_of_ne (hb.1 l) (Ne.symm hz)
        rw [if_neg hz]
        exact (tendsto_rpow_neg_atTop hp).comp tendsto_natCast_atTop_atTop
    let y : ℕ → Rows B := fun t a => (A γ₀ t (.logit a)).ket
    refine ⟨y, funext (E.mu_initial_ket_zero S hs A hA γ₀), ?_⟩
    have hcoord (t : ℕ) (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S t (z n) a) atTop (𝓝 (y t a)) := by
      have hread := Clip.adapted_readout E.φ E.data (E.routine S) hs 1 A hA t (.logit a)
        (fun n (z : (m : ℕ) → Draw H d m) => z n) hZ (fun n _ => γ n) γ₀
        (ae_of_all _ fun _ s _ => hγ s)
      filter_upwards [hread] with z hz
      refine hz.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hw := E.history_eq_mu_gains p hi hg ho.symm S hn (z n) t
      simp only [Clip.frozenStatistic, f, weights, trained, sub_self, γ, hw]
    have hall := ae_all_iff.2 (fun t => ae_all_iff.2 (hcoord t))
    exact hall.mono fun _ hz t => tendsto_pi_nhds.2 (hz t)
  · have hinactive : ¬ p.ActiveOutput := by
      rintro (h | h)
      · have hlast := hb.2.2
        change p.a (Fin.last (H+1)) + p.b (Fin.last (H+1)) > 1 at ho
        have hne : (Fin.last (H+1)).val ≠ 0 := by
          change H + 1 ≠ 0
          omega
        rw [AbcdParam.radius, if_neg hne] at h
        linarith
      · linarith
    have hinc (t : ℕ) : Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖) := by
      by_contra h
      exact hinactive ((E.nontrivial_iff p hi hg hb).mp ⟨S, t, h⟩)
    let m := AbcdParam.mup (H+1)
    obtain ⟨hm, _, _, _, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
    have hexp : m.outInit - p.outInit = -(p.outInit - 1) := by
      change m.outInit = 1 - 0 at hmOut
      rw [hmOut]
      ring
    have hscale : Tendsto (fun n : ℕ => (n : ℝ) ^ (m.outInit - p.outInit)) atTop (𝓝 0) := by
      rw [hexp]
      exact (tendsto_rpow_neg_atTop (sub_pos.mpr ho)).comp tendsto_natCast_atTop_atTop
    have hcoord (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S 0 (z n) a) atTop (𝓝 0) := by
      filter_upwards [(A 0 0 (.logit a)).ae (fun n z => z n) hZ] with z hz
      have hp : Tendsto (fun n : ℕ => (n : ℝ) ^ (m.outInit - p.outInit) *
          (A 0 0 (.logit a)).eval (z n)) atTop (𝓝 0) := by
        simpa only [zero_mul] using hscale.mul hz
      refine hp.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hμ : (A 0 0 (.logit a)).eval (z n) = logits E.φ E.data (initial m (z n)) a :=
        hA 0 0 (.logit a) n hn (z n)
      rw [hμ]
      exact (E.initial_logits_rescale p hi hm hn (z n) a).symm
    refine ⟨fun _ => 0, rfl, ?_⟩
    have hall : ∀ᵐ z ∂widthLaw H d, ∀ t,
        Tendsto (fun n => ‖E.f p S t (z n) - E.f p S 0 (z n)‖) atTop (𝓝 0) :=
      ae_all_iff.2 hinc
    filter_upwards [ae_all_iff.2 hcoord, hall] with z hz hzt
    intro t
    have hinit : Tendsto (fun n => E.f p S 0 (z n)) atTop (𝓝 0) :=
      tendsto_pi_nhds.2 hz
    have hdiff : Tendsto (fun n => E.f p S t (z n) - E.f p S 0 (z n)) atTop (𝓝 0) :=
      tendsto_zero_iff_norm_tendsto_zero.mpr (hzt t)
    simpa only [sub_add_cancel, zero_add] using hdiff.add hinit

/-- An eventual positive lower bound survives passage to the limit. -/
private theorem not_learns_of_fixes {post kernel : Bool} {l : Fin (H+1)}
    (hfix : E.Fixes p post kernel l) : ¬ E.Learns p post kernel l := by
  rintro ⟨S, t, c, hc, hlow⟩
  have hvan := hfix S t
  unfold Vanishes at hvan
  apply of_ae_widthLaw (H := H) (d := d)
  filter_upwards [hlow, hvan] with z hzlow hzvan
  exact (not_le_of_gt hc) (ge_of_tendsto hzvan hzlow)

/-- A hidden layer learns iff some hidden radius at or below it is zero [thm:abcdclassification]. -/
theorem learns_iff_prefix_zero (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (post kernel : Bool) (l : Fin (H+1)) :
    E.Learns p post kernel l ↔ ∃ j ≤ l, p.radius j.castSucc = 0 := by
  constructor
  · intro hl
    by_contra h
    exact E.not_learns_of_fixes p (E.fixes_before_active p hi hg hb l
      (fun j hj => lt_of_le_of_ne (hb.1 _) fun h0 => h ⟨j, hj, h0.symm⟩) post kernel) hl
  · rintro ⟨j, hj, hr⟩
    exact E.learns_after_active p hi hg hb l j hj hr post kernel

/-- Learning at some or the last hidden layer is r = 0; fixing all or the last is r > 0 [thm:abcdclassification]. -/
theorem feature_iff_zero (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (post kernel : Bool) :
    ((∃ l, E.Learns p post kernel l) ↔ p.r = 0) ∧
    (E.Learns p post kernel (Fin.last H) ↔ p.r = 0) ∧
    ((∀ l, E.Fixes p post kernel l) ↔ 0 < p.r) ∧
    (E.Fixes p post kernel (Fin.last H) ↔ 0 < p.r) := by
  rcases p.exponent_dichotomy hb with hz | hp
  · obtain ⟨j, hj⟩ := exists_zero_hidden_radius p hz
    have hlearn := E.learns_after_active p hi hg hb (Fin.last H) j (Fin.le_last j) hj post kernel
    have hnot : ¬ E.Fixes p post kernel (Fin.last H) :=
      fun hfix => E.not_learns_of_fixes p hfix hlearn
    refine ⟨⟨fun _ => hz, fun _ => ⟨Fin.last H, hlearn⟩⟩, ⟨fun _ => hz, fun _ => hlearn⟩,
      ⟨fun hfix => (hnot (hfix _)).elim, fun hpos => (hpos.ne' hz).elim⟩,
      ⟨fun hfix => (hnot hfix).elim, fun hpos => (hpos.ne' hz).elim⟩⟩
  · have hfix (l : Fin (H+1)) : E.Fixes p post kernel l := by
      refine E.fixes_before_active p hi hg hb l (fun j _ => ?_) post kernel
      have hle : p.r ≤ p.radius j.castSucc :=
        Finset.inf'_le (fun i : Fin (H+1) => p.radius i.castSucc) (Finset.mem_univ j)
      exact hp.trans_le hle
    have hnot (l : Fin (H+1)) : ¬ E.Learns p post kernel l :=
      E.not_learns_of_fixes p (hfix l)
    refine ⟨⟨?_, fun hz => (hp.ne' hz).elim⟩, ⟨fun hl => (hnot _ hl).elim, fun hz => (hp.ne' hz).elim⟩,
      ⟨fun _ => hp, fun _ => hfix⟩, ⟨fun _ => hp, fun _ => hfix _⟩⟩
    rintro ⟨l, hl⟩
    exact (hnot l hl).elim

/-- Both radius branches give an executed regime, including at resonance [TP4b:1675–1705]. -/
theorem regime_alternatives (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    (∃ l, E.Learns p true false l) ∨ E.OperatorRegime p := by
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  rcases p.exponent_dichotomy hb with hz | hp
  · exact Or.inl (hf.mpr hz)
  · exact Or.inr (E.positive_operator p hi hg hb hp)

def ExclusiveRegimes : Prop :=
  ((∃ l, E.Learns p true false l) ∧ ¬ E.OperatorRegime p) ∨
    (E.OperatorRegime p ∧ ¬ ∃ l, E.Learns p true false l)

/-- Off resonance exactly one of feature learning and the operator regime holds [cor:dichotomyMain]. -/
theorem nonresonant_dichotomy (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (h : ¬ E.Resonant p) : E.ExclusiveRegimes p := by
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  rcases p.exponent_dichotomy hb with hz | hp
  · exact Or.inl ⟨hf.mpr hz, E.nonresonant_exclusion p hi hg hb hn hz h⟩
  · exact Or.inr ⟨E.positive_operator p hi hg hb hp, fun he => hp.ne' (hf.mp he)⟩

/-- Exclusivity of the two regimes reduces to excluding the operator at resonance [TP4b:1709–1711]. -/
theorem resonant_exclusion_reduction (h₀ : E.StableInit p) (ht : E.StableTraining p)
    (hQ : ∀ t, E.FaithfulAt p t) (hnon : E.Nontrivial p) :
    E.ExclusiveRegimes p ↔ (E.Resonant p → ¬ E.OperatorRegime p) := by
  obtain ⟨hi, hg, hb⟩ := (E.stable_faithful p).mp ⟨h₀, ht, hQ⟩
  have hn := (E.nontrivial_iff p hi hg hb).mp hnon
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  have hzero (hres : E.Resonant p) : p.r = 0 := by
    refine (p.exponent_dichotomy hb).resolve_right fun hp => ?_
    obtain ⟨_, δ, _, hδ⟩ := hres
    have hsum : featurePower p δ = 0 := Finset.sum_eq_zero fun j _ => ite_eq_right
      (hp.trans_le (Finset.inf'_le (fun i : Fin (H+1) => p.radius i.castSucc) (Finset.mem_univ j))).ne'
    exact zero_ne_one (hsum.symm.trans hδ)
  constructor
  · intro h hres hop
    rcases h with h | h
    · exact h.2 hop
    · exact h.2 (hf.mpr (hzero hres))
  · intro h
    by_cases hres : E.Resonant p
    · exact Or.inl ⟨hf.mpr (hzero hres), h hres⟩
    · exact E.nonresonant_dichotomy p hi hg hb hn hres

/-- μP passes the exponent tests, is nontrivial, learns at every hidden layer and has no operator. -/
theorem mup_feature_learning :
    let q := AbcdParam.mup (H+1)
    q.InitStable ∧ q.InitFaithful ∧ q.TrainBounds ∧ E.Nontrivial q ∧
      (∀ post kernel l, E.Learns q post kernel l) ∧ ¬ E.OperatorRegime q := by
  intro q
  obtain ⟨hi, hg, hb, hn, hr, hhid, hlast⟩ := uniform_bounds (H := H) (le_refl (0 : ℝ)) (by norm_num)
  exact ⟨hi, hg, hb, (E.nontrivial_iff q hi hg hb).mpr hn,
    fun post kernel l => E.learns_after_active q hi hg hb l 0 (Fin.zero_le l) (hhid 0) post kernel,
    E.nonresonant_exclusion q hi hg hb hn hr fun h => h.1 hlast⟩

/-- NTP passes the exponent tests, is nontrivial, is in the operator regime and fixes every hidden layer. -/
theorem ntp_operator :
    let q := AbcdParam.ntp (H+1)
    q.InitStable ∧ q.InitFaithful ∧ q.TrainBounds ∧ E.Nontrivial q ∧ E.OperatorRegime q ∧
      ∀ post kernel l, E.Fixes q post kernel l ∧ ¬ E.Learns q post kernel l := by
  intro q
  obtain ⟨hi, hg, hb, hn, hr, hhid, _⟩ := uniform_bounds (H := H) (s := 1/2) (by norm_num) le_rfl
  have hfix (post kernel : Bool) (l : Fin (H+1)) : E.Fixes q post kernel l :=
    E.fixes_before_active q hi hg hb l
      (fun j _ => (by norm_num : (0 : ℝ) < 1/2).trans_eq (hhid j).symm) post kernel
  exact ⟨hi, hg, hb, (E.nontrivial_iff q hi hg hb).mpr hn,
    E.positive_operator q hi hg hb ((by norm_num : (0 : ℝ) < 1/2).trans_eq hr.symm),
    fun post kernel l => ⟨hfix post kernel l, E.not_learns_of_fixes q (hfix post kernel l)⟩⟩

end Experiment
end TensorEngine.TP4bLimits
