import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Training.Defs
import TensorEngine.Proofs.TP4Class.Exponents

namespace TensorEngine.TP4Class

open AbcParam

noncomputable section

/-- The displayed representative of UP with rate t [TP4:2532–2537, thm:uniformparam, §9a-16]. -/
def uniform (L : ℕ) (t : ℝ) : AbcParam L where
  a := Fin.lastCases (motive := fun _ => ℝ) (1 / 2) (fun i => t - firstIndicator i / 2)
  b := fun _ => 1 / 2 - t
  c := 0

/-- The Table 1 representative [TP4:956–965, defn:MUP]. -/
def muP (L : ℕ) : AbcParam L := uniform L 0

/-- The NTP column of tab:summary [TP4:288–298, 618–656]. -/
def ntp (L : ℕ) : AbcParam L :=
  ⟨fun j => if j.val = 0 then 0 else 1 / 2, fun _ => 0, 0⟩

/-- Standard weight scaling with the learning rate left free [TP4:829–831, eq:standardparam]. -/
def standard (L : ℕ) (c : ℝ) : AbcParam L :=
  ⟨fun _ => 0, fun j => if j.val = 0 then 0 else 1 / 2, c⟩

variable {L : ℕ} [hL : NeZero L]

include hL in
theorem uniform_half : uniform L (1 / 2) = ntp L := by
  apply AbcParam.ext
  · funext j
    refine Fin.lastCases
      (motive := fun k => (uniform L (1 / 2)).a k = (ntp L).a k) ?_ ?_ j
    · have hne : L ≠ 0 := NeZero.ne L
      simp only [uniform, ntp, Fin.lastCases_last, Fin.val_last, if_neg hne]
    · intro i
      simp only [uniform, ntp, Fin.lastCases_castSucc, Fin.val_castSucc, firstIndicator]
      by_cases hi : i.val = 0 <;> norm_num [hi]
  · funext j
    norm_num [uniform, ntp]
  · rfl

theorem uniform_spec {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    (uniform L t).UniformMaximal ∧ (uniform L t).r = t := by
  have ht0 : 0 ≤ t := ht.1
  have htHalf : t ≤ 1 / 2 := ht.2
  have hInitCost : (uniform L t).initCost (Fin.last L) = 1 - t := by
    simp only [initCost, uniform, Fin.lastCases_last]
    linarith
  have hStepCost : (uniform L t).stepCost (Fin.last L) = 1 := by
    norm_num [stepCost, uniform, Fin.lastCases_last]
  have hMin : min ((uniform L t).initCost (Fin.last L)) ((uniform L t).stepCost (Fin.last L)) =
      1 - t := by
    rw [hInitCost, hStepCost]
    exact min_eq_left (by linarith only [ht0])
  have hLayer (i : Fin L) : (uniform L t).layerR i = t := by
    rw [layerR, hMin]
    simp only [bodyCost, stepCost, uniform, Fin.lastCases_castSucc]
    linarith
  have hr : (uniform L t).r = t := by
    unfold r
    rw [show (uniform L t).layerR = (fun _ : Fin L => t) from funext hLayer, Finset.inf'_const]
  have hInit : (uniform L t).InitStable := by
    constructor
    · intro i
      simp only [initCost, uniform, Fin.lastCases_castSucc]
      linarith
    · rw [hInitCost]
      linarith only [htHalf]
  have hReadout : (uniform L t).initCost (Fin.last L) + (uniform L t).r = 1 := by
    rw [hInitCost, hr, sub_add_cancel]
  have hStable : (uniform L t).Pseudostable := by
    refine ⟨hInit, ?_, ⟨hStepCost.ge, hReadout.ge⟩⟩
    rw [BodyStable, hr]
    exact ht0
  exact ⟨⟨hStable, fun i => (hLayer i).trans hr.symm, hStepCost, hReadout⟩, hr⟩

theorem uniform_readout_costs {p : AbcParam L} (h : p.UniformMaximal) :
    p.stepCost (Fin.last L) = 1 ∧ p.initCost (Fin.last L) = 1 - p.r ∧
      p.r ∈ Set.Icc (0 : ℝ) (1 / 2) := by
  have hInit : p.InitStable := h.1.1
  have hInitLower : 1 / 2 ≤ p.initCost (Fin.last L) := hInit.2
  have hBody : 0 ≤ p.r := h.1.2.1
  have hUpdate : p.stepCost (Fin.last L) = 1 := h.2.2.1
  have hReadout : p.initCost (Fin.last L) + p.r = 1 := h.2.2.2
  refine ⟨hUpdate, ?_, ⟨hBody, ?_⟩⟩
  · linarith only [hReadout]
  · linarith only [hInitLower, hReadout]

theorem uniform_hidden_costs {p : AbcParam L} (h : p.UniformMaximal) (i : Fin L) :
    p.initCost i.castSucc = (1 - firstIndicator i) / 2 ∧
    p.stepCost i.castSucc = 2 * p.r - firstIndicator i := by
  obtain ⟨hstep, hinit, hr⟩ := uniform_readout_costs h
  have hle : p.initCost (Fin.last L) ≤ p.stepCost (Fin.last L) := by
    rw [hinit, hstep]
    linarith only [hr.1]
  have hi : p.layerR i = p.r := h.2.1 i
  rw [layerR, min_eq_left hle, bodyCost, hinit] at hi
  exact ⟨h.1.1.1 i, by linarith only [hi]⟩

theorem uniform_orbit {p : AbcParam L} (h : p.UniformMaximal) :
    SameOrbit (uniform L p.r) p := by
  obtain ⟨hstep, hinit, _⟩ := uniform_readout_costs h
  have hcosts (j : Fin (L + 1)) :
      (uniform L p.r).initCost j = p.initCost j ∧
        (uniform L p.r).stepCost j = p.stepCost j := by
    induction j using Fin.lastCases with
    | last =>
      constructor
      · calc
          (uniform L p.r).initCost (Fin.last L) = 1 - p.r := by
            simp only [initCost, uniform, Fin.lastCases_last]
            ring
          _ = _ := hinit.symm
      · calc
          (uniform L p.r).stepCost (Fin.last L) = 1 := by
            norm_num [stepCost, uniform, Fin.lastCases_last]
          _ = _ := hstep.symm
    | cast i =>
      obtain ⟨hi, hs⟩ := uniform_hidden_costs h i
      constructor
      · calc
          (uniform L p.r).initCost i.castSucc = (1 - firstIndicator i) / 2 := by
            simp only [initCost, uniform, Fin.lastCases_castSucc]
            ring
          _ = _ := hi.symm
      · calc
          (uniform L p.r).stepCost i.castSucc = 2 * p.r - firstIndicator i := by
            simp only [stepCost, uniform, Fin.lastCases_castSucc]
            ring
          _ = _ := hs.symm
  exact (sameOrbit_iff_costs (uniform L p.r) p).2
    ⟨funext fun j => (hcosts j).1, funext fun j => (hcosts j).2⟩

/-- The admissible rates and the entire fiber at each rate [TP4:2532–2537, thm:uniformparam]. -/
theorem uniform_characterization (p : AbcParam L) (t : ℝ) :
    p.UniformMaximal ∧ p.r = t ↔ t ∈ Set.Icc (0 : ℝ) (1 / 2) ∧ SameOrbit (uniform L t) p := by
  constructor
  · rintro ⟨h, rfl⟩
    exact ⟨(uniform_readout_costs h).2.2, uniform_orbit h⟩
  · rintro ⟨ht, θ, rfl⟩
    obtain ⟨hm, hr⟩ := uniform_spec (L := L) ht
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hu⟩ := conditions_shift (uniform L t) θ
    exact ⟨hu.mpr hm, (rates_shift _ _).2.trans hr⟩

theorem fullyMaximal_iff_uniform_zero (p : AbcParam L) :
    p.FullyMaximal ↔ p.UniformMaximal ∧ p.r = 0 := by
  constructor
  · rintro ⟨hstable, hupdated, hinit⟩
    have hbody (i : Fin L) : p.layerR i = 0 := by
      simpa only [MaxUpdated, Fin.lastCases_castSucc] using hupdated i.castSucc
    have hr : p.r = 0 := by
      obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.layerR
      exact hi.trans (hbody i)
    have hstep : p.ReadoutMaxUpdate := by
      simpa only [MaxUpdated, Fin.lastCases_last] using hupdated (Fin.last L)
    exact ⟨⟨hstable, fun i => (hbody i).trans hr.symm, hstep, hinit⟩, hr⟩
  · rintro ⟨⟨hstable, hbody, hstep, hinit⟩, hr⟩
    refine ⟨hstable, ?_, hinit⟩
    intro j
    induction j using Fin.lastCases with
    | last => simpa only [MaxUpdated, Fin.lastCases_last] using hstep
    | cast i => simpa only [MaxUpdated, Fin.lastCases_castSucc] using (hbody i).trans hr

/-- The unique pseudostable μP orbit meeting all the exponent equalities [TP4:1010–1013, thm:MUPvertex]. -/
theorem muP_characterization (p : AbcParam L) : p.FullyMaximal ↔ SameOrbit (muP L) p := by
  rw [fullyMaximal_iff_uniform_zero, uniform_characterization]
  exact ⟨And.right, fun h => ⟨⟨le_rfl, by norm_num⟩, h⟩⟩

/-- “$\mu$P is the unique stable abc-parametrization with this property.” [TP4:1012, thm:MUPvertex]. -/
theorem muP_literal_counterexample :
    (muP L).FullyMaximal ∧ ((muP L).shift 1).FullyMaximal ∧ (muP L).shift 1 ≠ muP L := by
  refine ⟨(muP_characterization _).2 ⟨0, (shift_zero _).symm⟩,
    (muP_characterization _).2 ⟨1, rfl⟩, ?_⟩
  intro h
  have hc := congrArg AbcParam.c h
  norm_num [muP, uniform, shift] at hc

/-- One SGD step in effective weights, with scalar input and a shared standard Gaussian draw [TP4:273–285]. -/
def scalarInputStep {n : ℕ} (p : AbcParam 1) (φ φ' dloss : ℝ → ℝ) (η : ℝ)
    (E : Fin n → Fin 2 → ℝ) (ξ ξ' : Fin 1 → ℝ) : ℝ :=
  let U : Fin n → Fin 1 → ℝ := fun i j => (n : ℝ) ^ (-p.initCost 0) * Programs.Training.Ue E i j
  let v : Fin n → ℝ := fun i => (n : ℝ) ^ (-p.initCost 1) * Programs.Training.ve (d := 1) E i
  Programs.Training.outAfter φ φ' dloss 1 (η * (n : ℝ) ^ (-p.stepCost 0))
    (η * (n : ℝ) ^ (-p.stepCost 1)) U v ξ ξ'

open Programs.Training in
/-- Apply the shared SGD rate to the stored parameters of defn:abc [MP:25–27]. -/
def storedWeightStep {n : ℕ} (p : AbcParam 1) (φ φ' dloss : ℝ → ℝ) (η : ℝ)
    (E : Fin n → Fin 2 → ℝ) (ξ ξ' : Fin 1 → ℝ) : ℝ :=
  let m := fun j => (n : ℝ) ^ (-p.a j)
  let u := fun i (j : Fin 1) => (n : ℝ) ^ (-p.b 0) * Ue E i j
  let v := fun i => (n : ℝ) ^ (-p.b 1) * ve (d := 1) E i
  let U := fun i j => m 0 * u i j
  let V := fun i => m 1 * v i
  let χ := chi φ dloss 1 U V ξ
  let lr := η * (n : ℝ) ^ (-p.c)
  let u' := fun i j => u i j - lr * (m 0 * gradU φ' 1 χ U V ξ i j)
  let v' := fun i => v i - lr * (m 1 * gradV φ 1 χ U ξ i)
  out φ 1 (fun i j => m 0 * u' i j) (fun i => m 1 * v' i) ξ'

open Programs.Training in
/-- Each multiplier enters both the stored gradient and the effective weight after the step. -/
theorem storedWeightStep_eq_scalarInputStep {n : ℕ} (p : AbcParam 1) (φ φ' dloss : ℝ → ℝ)
    (η : ℝ) (E : Fin n → Fin 2 → ℝ) (ξ ξ' : Fin 1 → ℝ) :
    storedWeightStep p φ φ' dloss η E ξ ξ' = scalarInputStep p φ φ' dloss η E ξ ξ' := by
  by_cases hn : n = 0
  · subst n
    simp [storedWeightStep, scalarInputStep, outAfter, out, Ops.linear_apply]
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have hi (j : Fin 2) (e : ℝ) :
      (n : ℝ) ^ (-p.a j) * ((n : ℝ) ^ (-p.b j) * e) = (n : ℝ) ^ (-p.initCost j) * e := by
    have hexp : -p.a j + -p.b j = -p.initCost j := by
      unfold initCost
      ring
    rw [← mul_assoc, ← Real.rpow_add hn', hexp]
  have hs (j : Fin 2) (e g : ℝ) :
      (n : ℝ) ^ (-p.a j) * ((n : ℝ) ^ (-p.b j) * e -
        (η * (n : ℝ) ^ (-p.c)) * ((n : ℝ) ^ (-p.a j) * g)) =
      (n : ℝ) ^ (-p.initCost j) * e - (η * (n : ℝ) ^ (-p.stepCost j)) * g := by
    have hexp : -p.stepCost j = (-p.a j + -p.a j) + -p.c := by
      unfold stepCost
      ring
    rw [mul_sub, hi, hexp, Real.rpow_add hn', Real.rpow_add hn']
    ring
  simp only [storedWeightStep, scalarInputStep, outAfter, stepU, stepV, hi, hs]

theorem scalarInputStep_shift {n : ℕ} (p : AbcParam 1) (θ : ℝ) (φ φ' dloss : ℝ → ℝ)
    (η : ℝ) (E : Fin n → Fin 2 → ℝ) (ξ ξ' : Fin 1 → ℝ) :
    storedWeightStep (p.shift θ) φ φ' dloss η E ξ ξ' = storedWeightStep p φ φ' dloss η E ξ ξ' := by
  obtain ⟨hi, hs⟩ := costs_shift p θ
  simp only [storedWeightStep_eq_scalarInputStep, scalarInputStep, ← hi, ← hs]

open Programs.Training MeasureTheory ProbabilityTheory in
/-- “$f_t(\xi)$ stays fixed for all $t$ and $\xi$ if we set $a_{l}\gets a_{l}+\theta,\ b_{l}\gets b_{l}-\theta,\ c\gets c-2\theta$.” [TP4:664]. -/
theorem single_layer_shift_counterexample :
    let p := muP 1
    let q : AbcParam 1 := ⟨fun j => if j.val = 0 then p.a j + 1 else p.a j,
      fun j => if j.val = 0 then p.b j - 1 else p.b j, p.c - 2⟩
    let f₁ := fun (z : AbcParam 1) (E : Fin 2 → Fin 2 → ℝ) =>
      storedWeightStep z Ops.tanhAct (Ops.tanhVjp 1) (fun _ => 1) 1 E (fun _ => 1) (fun _ => 1)
    p.FullyMaximal ∧ ¬ q.LogitStable ∧ 0 < (Limits.weightLaw 2 2) {E | f₁ p E ≠ f₁ q E} := by
  intro p q f₁
  have e0 (x : ℝ) (g : Fin 1 → ℝ) : Fin.lastCases (motive := fun _ : Fin 2 => ℝ) x g 0 = g 0 :=
    Fin.lastCases_castSucc (motive := fun _ : Fin 2 => ℝ) (last := x) (cast := g) (i := (0 : Fin 1))
  have e1 (x : ℝ) (g : Fin 1 → ℝ) : Fin.lastCases (motive := fun _ : Fin 2 => ℝ) x g 1 = x :=
    Fin.lastCases_last (motive := fun _ : Fin 2 => ℝ) (last := x) (cast := g)
  have hpInit0 : p.initCost 0 = 0 := by
    norm_num [p, muP, uniform, initCost, firstIndicator, e0]
  have hpInit1 : p.initCost 1 = 1 := by
    norm_num [p, muP, uniform, initCost, e1]
  have hpStep0 : p.stepCost 0 = -1 := by
    norm_num [p, muP, uniform, stepCost, firstIndicator, e0]
  have hpStep1 : p.stepCost 1 = 1 := by
    norm_num [p, muP, uniform, stepCost, e1]
  have hqInit (j : Fin 2) : q.initCost j = p.initCost j := by
    by_cases hj : j.val = 0
    · simp only [q, initCost, if_pos hj]
      ring
    · simp only [q, initCost, if_neg hj]
  have hqStep0 : q.stepCost 0 = -1 := by
    change 2 * (p.a 0 + 1) + (p.c - 2) = -1
    have hp : 2 * p.a 0 + p.c = -1 := hpStep0
    linarith
  have hqStep1 : q.stepCost 1 = -1 := by
    change 2 * p.a 1 + (p.c - 2) = -1
    have hp : 2 * p.a 1 + p.c = 1 := hpStep1
    linarith
  refine ⟨(muP_characterization p).2 ⟨0, (shift_zero p).symm⟩, ?_, ?_⟩
  · intro h
    have hread : 1 ≤ q.stepCost 1 := h.1
    rw [hqStep1] at hread
    norm_num at hread
  · let v (E : Fin 2 → Fin 2 → ℝ) (i : Fin 2) := (1 / 2 : ℝ) * E i 1
    let h (E : Fin 2 → Fin 2 → ℝ) (i : Fin 2) :=
      E i 0 - 2 * (v E i * Ops.tanhVjp 1 (E i 0))
    have hfirst : (0 : Fin 1).castSucc = (0 : Fin 2) := rfl
    have hlast : Fin.last 1 = (1 : Fin 2) := rfl
    have hwidth : ((2 : ℕ) : ℝ) = 2 := by norm_num
    have hhalf : (2 : ℝ) ^ (-1 : ℝ) = 1 / 2 := by rw [Real.rpow_neg_one, one_div]
    -- Both parameters use the same Gaussian entries and the derivative of the loss f ↦ f.
    have hlogit (z : AbcParam 1) (hz0 : z.initCost 0 = 0) (hz1 : z.initCost 1 = 1)
        (hzU : z.stepCost 0 = -1) (E : Fin 2 → Fin 2 → ℝ) :
        f₁ z E = ∑ i : Fin 2,
          (v E i - (2 : ℝ) ^ (-z.stepCost 1) * Ops.tanhAct (E i 0)) * Ops.tanhAct (h E i) := by
      simp only [f₁, storedWeightStep_eq_scalarInputStep, scalarInputStep, hz0, hz1, hzU, hwidth, neg_zero, neg_neg,
        Real.rpow_zero, Real.rpow_one, hhalf, outAfter, out, stepU, stepV, gradU, gradV,
        chi, hid, Ops.linear_apply, Fin.sum_univ_one, Nat.cast_one, Real.sqrt_one, div_one,
        one_mul, mul_one, Ue, ve, hfirst, hlast, v, h]
    let intervals (j : Fin 2) : Set ℝ := if j.val = 0 then Set.Ioi 0 else Set.Iio 0
    have hI0 : intervals 0 = Set.Ioi 0 := if_pos (rfl : (0 : Fin 2).val = 0)
    have hI1 : intervals 1 = Set.Iio 0 := if_neg (show (1 : Fin 2).val ≠ 0 from Nat.one_ne_zero)
    let row : Set (Fin 2 → ℝ) := Set.univ.pi intervals
    have hrow : 0 < (Measure.pi fun _ : Fin 2 => gaussianReal 0 1) row := by
      rw [show row = Set.univ.pi intervals from rfl, Measure.pi_pi, Fin.prod_univ_two, hI0, hI1]
      refine pos_iff_ne_zero.mpr (mul_ne_zero ?_ ?_)
      · intro hnull
        exact (show volume (Set.Ioi (0 : ℝ)) ≠ 0 by simp)
          (gaussianReal_absolutelyContinuous' 0 one_ne_zero hnull)
      · intro hnull
        exact (show volume (Set.Iio (0 : ℝ)) ≠ 0 by simp)
          (gaussianReal_absolutelyContinuous' 0 one_ne_zero hnull)
    let rect : Set (Fin 2 → Fin 2 → ℝ) := Set.univ.pi fun _ => row
    have hrect : 0 < Limits.weightLaw 2 2 rect := by
      rw [Limits.weightLaw, show rect = Set.univ.pi (fun _ => row) from rfl, Measure.pi_pi, Fin.prod_univ_two]
      exact pos_iff_ne_zero.mpr (mul_ne_zero hrow.ne' hrow.ne')
    refine hrect.trans_le (measure_mono ?_)
    intro E hE
    have hmem (i j : Fin 2) : E i j ∈ intervals j :=
      Set.mem_pi.mp (Set.mem_pi.mp hE i (Set.mem_univ i)) j (Set.mem_univ j)
    have tanh_pos {x : ℝ} (hx : 0 < x) : 0 < Real.tanh x := by
      simpa only [Real.tanh_zero] using tanh_strictMono hx
    have hterm (i : Fin 2) :
        (v E i - 2 * Ops.tanhAct (E i 0)) * Ops.tanhAct (h E i) <
          (v E i - (1 / 2) * Ops.tanhAct (E i 0)) * Ops.tanhAct (h E i) := by
      have hu : 0 < E i 0 := by simpa only [hI0, Set.mem_Ioi] using hmem i 0
      have hv : E i 1 < 0 := by simpa only [hI1, Set.mem_Iio] using hmem i 1
      have hv' : v E i < 0 := mul_neg_of_pos_of_neg (by norm_num) hv
      have hd : 0 ≤ Ops.tanhVjp 1 (E i 0) := by
        rw [Ops.tanhVjp_real, one_mul]
        nlinarith [mul_nonneg (sub_nonneg.mpr (Real.tanh_lt_one (E i 0)).le)
          (add_nonneg zero_le_one (tanh_pos hu).le)]
      have hh : 0 < h E i :=
        sub_pos.mpr ((mul_nonpos_of_nonneg_of_nonpos (by norm_num : (0 : ℝ) ≤ 2)
          (mul_nonpos_of_nonpos_of_nonneg hv'.le hd)).trans_lt hu)
      have ha : 0 < Ops.tanhAct (E i 0) := by simpa only [Ops.tanhAct_real] using tanh_pos hu
      have ha' : 0 < Ops.tanhAct (h E i) := by simpa only [Ops.tanhAct_real] using tanh_pos hh
      exact mul_lt_mul_of_pos_right (by linarith) ha'
    change f₁ p E ≠ f₁ q E
    apply ne_of_gt
    rw [hlogit p hpInit0 hpInit1 hpStep0 E,
      hlogit q ((hqInit 0).trans hpInit0) ((hqInit 1).trans hpInit1) hqStep0 E,
      hpStep1, hqStep1, hhalf, neg_neg, Real.rpow_one]
    simpa only [Fin.sum_univ_two] using add_lt_add (hterm 0) (hterm 1)

/-- NTP is the uniform maximal-readout orbit at the critical initialization exponent [TP4:2524–2530, thm:NTPvertex]. -/
theorem ntp_characterization (p : AbcParam L) :
    p.UniformMaximal ∧ p.CriticalReadoutInit ↔ SameOrbit (ntp L) p := by
  have half : p.UniformMaximal ∧ p.CriticalReadoutInit ↔ p.UniformMaximal ∧ p.r = 1 / 2 := by
    unfold CriticalReadoutInit
    constructor <;> rintro ⟨h, he⟩ <;> refine ⟨h, ?_⟩ <;>
      linarith [(uniform_readout_costs h).2.1]
  rw [half, uniform_characterization, uniform_half (L := L)]
  exact ⟨And.right, fun h => ⟨⟨by norm_num, le_rfl⟩, h⟩⟩

/-- The zero-rate case has an attaining hidden matrix, and the positive case makes every hidden rate strict [MP:49–53]. -/
theorem exponent_dichotomy {p : AbcParam L} (h : p.BodyStable) :
    (p.r = 0 ∧ ∃ i : Fin L, p.layerR i = 0) ∨
    (0 < p.r ∧ ∀ i : Fin L, 0 < p.layerR i) := by
  rcases eq_or_lt_of_le h with he | hp
  · obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.layerR
    exact Or.inl ⟨he.symm, i, hi.symm.trans he.symm⟩
  · exact Or.inr ⟨hp, fun i => hp.trans_le (Finset.inf'_le p.layerR (Finset.mem_univ i))⟩

/-- The exponent bound used in the proof of thm:main(4) [MP:1149–1151]. -/
theorem initCost_of_r_zero {p : AbcParam L} (h : p.LogitStable) (hr : p.r = 0) :
    1 ≤ p.initCost (Fin.last L) := by
  simpa only [hr, add_zero] using h.2

include hL in
/-- The readout follows the fan-in initialization rule. -/
private theorem standard_initCost_last (c : ℝ) :
    (standard L c).initCost (Fin.last L) = 1 / 2 := by
  change (0 : ℝ) + (if L = 0 then 0 else 1 / 2) = 1 / 2
  rw [if_neg (NeZero.ne L), zero_add]

include hL in
/-- Only the input indicator distinguishes the hidden rates in SP. -/
private theorem standard_layerR (c : ℝ) (i : Fin L) :
    (standard L c).layerR i = min (1 / 2 : ℝ) c + c - 1 + firstIndicator i := by
  unfold layerR bodyCost
  rw [standard_initCost_last (L := L) c]
  simp only [stepCost, standard, mul_zero, zero_add, add_sub_assoc, add_assoc]

/-- The input contribution can only increase the rate. -/
private theorem firstIndicator_nonneg (i : Fin L) : 0 ≤ firstIndicator i := by
  unfold firstIndicator
  split <;> norm_num

theorem standard_stable_iff (c : ℝ) : (standard L c).Pseudostable ↔ 1 ≤ c := by
  unfold Pseudostable InitStable BodyStable LogitStable
  constructor
  · intro h
    simpa only [stepCost, standard, mul_zero, zero_add] using h.2.2.1
  · intro hc
    have hhalf : (1 / 2 : ℝ) ≤ c := by linarith only [hc]
    have hr : (1 / 2 : ℝ) ≤ (standard L c).r := by
      unfold r
      refine (Finset.le_inf'_iff Finset.univ_nonempty (standard L c).layerR).2 ?_
      intro i _
      rw [standard_layerR c i, min_eq_left hhalf]
      linarith only [hc, firstIndicator_nonneg i]
    refine ⟨⟨?_, (standard_initCost_last (L := L) c).symm.le⟩, ?_, ?_, ?_⟩
    · intro i
      change (0 : ℝ) + (if i.val = 0 then 0 else 1 / 2) =
        (1 - (if i.val = 0 then 1 else 0)) / 2
      by_cases hi : i.val = 0 <;> norm_num [hi]
    · linarith only [hr]
    · simpa only [stepCost, standard, mul_zero, zero_add] using hc
    · rw [standard_initCost_last (L := L) c]
      linarith only [hr]

theorem standard_rate (c : ℝ) :
    (standard L c).r = min (1 / 2 : ℝ) c + c - 1 + (if L = 1 then 1 else 0) := by
  have hmin : ∃ i : Fin L, firstIndicator i = (if L = 1 then 1 else 0) ∧
      ∀ j : Fin L, firstIndicator i ≤ firstIndicator j := by
    have hpos : 0 < L := Nat.pos_of_ne_zero (NeZero.ne L)
    by_cases h : L = 1
    · refine ⟨⟨0, hpos⟩, by simp [firstIndicator, h], ?_⟩
      intro j
      have hjlt : j.val < L := j.isLt
      have hj : j.val = 0 := by omega
      simp [firstIndicator, hj]
    · have hlt : 1 < L := by omega
      refine ⟨⟨1, hlt⟩, by simp [firstIndicator, h], ?_⟩
      intro j
      simpa [firstIndicator] using firstIndicator_nonneg j
  obtain ⟨i, hi, hmin⟩ := hmin
  unfold r
  calc
    _ = (standard L c).layerR i := by
      refine le_antisymm (Finset.inf'_le (standard L c).layerR (Finset.mem_univ i)) ?_
      refine (Finset.le_inf'_iff Finset.univ_nonempty (standard L c).layerR).2 ?_
      intro j _
      rw [standard_layerR c i, standard_layerR c j]
      linarith only [hmin j]
    _ = _ := by rw [standard_layerR c i, hi]

-- [TP4:649] “\multicolumn{2}{l}{$a_{L+1}+b_{L+1}+r$} & 1 & 1 & 1 & 1\tabularnewline”
/-- At L = 1 the SP minimum is a singleton, correcting “$r$ & \cref{def:rMain} & $\nicefrac 1 2$” [TP4:646]. -/
theorem standard_one_layer_table :
    (standard 1 1).Pseudostable ∧ (standard 1 1).ReadoutMaxUpdate ∧
      (standard 1 1).r = 3 / 2 ∧ (standard 1 1).initCost 1 + (standard 1 1).r = 2 := by
  refine ⟨(standard_stable_iff (L := 1) 1).2 le_rfl, ?_, ?_⟩
  · norm_num [ReadoutMaxUpdate, stepCost, standard]
  · rw [standard_rate]
    norm_num [initCost, standard, min_def]

/-- The pseudostable SP exponents require c ≥ 1 and give positive r [TP4:895–898, eq:standardparam]. -/
theorem standard_positive_rate {c : ℝ} (h : (standard L c).Pseudostable) :
    1 ≤ c ∧ 0 < (standard L c).r := by
  have hc := (standard_stable_iff (L := L) c).mp h
  refine ⟨hc, ?_⟩
  rw [standard_rate, min_eq_left (show (1 / 2 : ℝ) ≤ c by linarith)]
  split <;> linarith

end
end TensorEngine.TP4Class
