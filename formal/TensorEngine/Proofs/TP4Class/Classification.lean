import TensorEngine.Proofs.TP4Class.Exponents
import TensorEngine.Proofs.Programs.Training.Defs
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.OpsReal.Elementwise
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Tactic.NormNum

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
  sorry

theorem uniform_spec {t : ℝ} (ht : t ∈ Set.Icc (0 : ℝ) (1 / 2)) :
    (uniform L t).UniformMaximal ∧ (uniform L t).r = t := by
  sorry

theorem uniform_readout_costs {p : AbcParam L} (h : p.UniformMaximal) :
    p.stepCost (Fin.last L) = 1 ∧ p.initCost (Fin.last L) = 1 - p.r ∧
      p.r ∈ Set.Icc (0 : ℝ) (1 / 2) := by
  sorry

theorem uniform_hidden_costs {p : AbcParam L} (h : p.UniformMaximal) (i : Fin L) :
    p.initCost i.castSucc = (1 - firstIndicator i) / 2 ∧
    p.stepCost i.castSucc = 2 * p.r - firstIndicator i := by
  sorry

theorem uniform_orbit {p : AbcParam L} (h : p.UniformMaximal) :
    SameOrbit (uniform L p.r) p := by
  sorry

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
  sorry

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

theorem scalarInputStep_shift {n : ℕ} (p : AbcParam 1) (θ : ℝ) (φ φ' dloss : ℝ → ℝ)
    (η : ℝ) (E : Fin n → Fin 2 → ℝ) (ξ ξ' : Fin 1 → ℝ) :
    scalarInputStep (p.shift θ) φ φ' dloss η E ξ ξ' = scalarInputStep p φ φ' dloss η E ξ ξ' := by
  obtain ⟨hi, hs⟩ := costs_shift p θ
  simp only [scalarInputStep, ← hi, ← hs]

/-- “$f_t(\xi)$ stays fixed for all $t$ and $\xi$ if we set $a_{l}\gets a_{l}+\theta,\ b_{l}\gets b_{l}-\theta,\ c\gets c-2\theta$.” [TP4:664]. -/
theorem single_layer_shift_counterexample :
    let p := muP 1
    let q : AbcParam 1 := ⟨fun j => if j.val = 0 then p.a j + 1 else p.a j,
      fun j => if j.val = 0 then p.b j - 1 else p.b j, p.c - 2⟩
    let f₁ := fun (z : AbcParam 1) (E : Fin 2 → Fin 2 → ℝ) =>
      scalarInputStep z Ops.tanhAct (Ops.tanhVjp 1) (fun _ => 1) 1 E (fun _ => 1) (fun _ => 1)
    p.FullyMaximal ∧ ¬ q.LogitStable ∧ 0 < (Limits.weightLaw 2 2) {E | f₁ p E ≠ f₁ q E} := by
  sorry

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
