import TensorEngine.Proofs.TP4Class.Exponents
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

/-- The unique stable μP orbit with all the maximalities [TP4:1010–1013, thm:MUPvertex]. -/
theorem muP_characterization (p : AbcParam L) : p.FullyMaximal ↔ SameOrbit (muP L) p := by
  rw [fullyMaximal_iff_uniform_zero, uniform_characterization]
  exact ⟨And.right, fun h => ⟨⟨le_rfl, by norm_num⟩, h⟩⟩

/-- “$\mu$P is the unique stable abc-parametrization with this property.” [TP4:1012, thm:MUPvertex]. -/
theorem muP_literal_counterexample :
    ((muP L).shift 1).FullyMaximal ∧ (muP L).shift 1 ≠ muP L := by
  refine ⟨(muP_characterization _).2 ⟨1, rfl⟩, ?_⟩
  intro h
  have hc := congrArg AbcParam.c h
  norm_num [muP, uniform, shift] at hc

/-- The one-layer reading of “$f_t(\xi)$ stays fixed for all $t$ and $\xi$” fails [TP4:664, stmt:SGDsymmetry]. -/
theorem single_layer_shift_counterexample :
    let p := muP 1
    let q : AbcParam 1 := ⟨fun j => if j.val = 0 then p.a j + 1 else p.a j,
      fun j => if j.val = 0 then p.b j - 1 else p.b j, p.c - 2⟩
    p.FullyMaximal ∧ ¬ q.LogitStable := by
  sorry

/-- NTP is the unique uniform maximal-readout orbit with unit-order logit variance [TP4:2524–2530, thm:NTPvertex]. -/
theorem ntp_characterization (p : AbcParam L) :
    p.UniformMaximal ∧ p.OrderOneInitLogit ↔ SameOrbit (ntp L) p := by
  have half : p.UniformMaximal ∧ p.OrderOneInitLogit ↔ p.UniformMaximal ∧ p.r = 1 / 2 := by
    unfold OrderOneInitLogit
    constructor <;> rintro ⟨h, he⟩ <;> refine ⟨h, ?_⟩ <;>
      linarith [(uniform_readout_costs h).2.1]
  rw [half, uniform_characterization, uniform_half (L := L)]
  exact ⟨And.right, fun h => ⟨⟨by norm_num, le_rfl⟩, h⟩⟩

/-- The two exclusive exponent cases already exhaust the stable set [TP4:766–768, cor:dichotomyMain]. -/
theorem exponent_dichotomy {p : AbcParam L} (h : p.Stable) :
    (p.r = 0 ∨ 0 < p.r) ∧ ¬ (p.r = 0 ∧ 0 < p.r) := by
  exact ⟨(eq_or_lt_of_le h.2.1).imp Eq.symm id, fun ⟨he, hp⟩ => (ne_of_gt hp) he⟩

/-- The initial readout decay in thm:main(4) follows from logit stability alone [MP:146–178, 1143–1156]. -/
theorem initCost_of_r_zero {p : AbcParam L} (h : p.LogitStable) (hr : p.r = 0) :
    1 ≤ p.initCost (Fin.last L) := by
  simpa only [hr, add_zero] using h.2

theorem standard_stable_iff (c : ℝ) : (standard L c).Stable ↔ 1 ≤ c := by
  sorry

theorem standard_rate {c : ℝ} (hc : 1 ≤ c) :
    (standard L c).r = c - 1 / 2 + (if L = 1 then 1 else 0) := by
  sorry

/-- At L = 1 the SP minimum is a singleton, correcting “$r$ & \cref{def:rMain} & $\nicefrac 1 2$” [TP4:646]. -/
theorem standard_one_layer_table :
    (standard 1 1).Stable ∧ (standard 1 1).r = 3 / 2 := by
  refine ⟨(standard_stable_iff (L := 1) 1).2 le_rfl, ?_⟩
  rw [standard_rate (L := 1) (c := 1) le_rfl]
  norm_num

/-- Standard scaling needs at most order 1/n SGD and has positive r [TP4:895–898, eq:standardparam]. -/
theorem standard_positive_rate {c : ℝ} (h : (standard L c).Stable) :
    1 ≤ c ∧ 0 < (standard L c).r := by
  have hc := (standard_stable_iff (L := L) c).mp h
  refine ⟨hc, ?_⟩
  rw [standard_rate (L := L) hc]
  split <;> linarith

end
end TensorEngine.TP4Class
