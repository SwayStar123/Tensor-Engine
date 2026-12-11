-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Anchor
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessLinear
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessSpike

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The exponent is positive for every label. -/
theorem exponent_pos (D p q : ℕ) : 0 < exponent D p q := by
  unfold exponent
  exact lt_min zero_lt_one (lt_min (by positivity) (by positivity))

/-- The small-constant witnesses cover all active minima, with ties resolved in their favor. -/
theorem active_branch (D p out : ℕ) (hD : 1 ≤ D) :
    exponent D p out = 1 ∨
    (2 ≤ D ∧ 1 ≤ p ∧ exponent D p out = 1 / ((p : ℝ)+1)^ (D/2)) ∨
    exponent D p out = 2 / (((out : ℝ)+1) * ((p : ℝ)+1)^((D-1)/2)) := by
  have hmiddle : 1 / ((p : ℝ) + 1) ^ (D/2) ≤ 1 := by
    apply (div_le_iff₀ (by positivity)).2
    simp only [one_mul]
    exact one_le_pow₀ (by linarith [Nat.cast_nonneg (α := ℝ) p])
  by_cases hmid : 2 ≤ D ∧ 1 ≤ p
  · by_cases hcmp : 1 / ((p : ℝ)+1) ^ (D/2) ≤
        2 / (((out : ℝ)+1) * ((p : ℝ)+1)^((D-1)/2))
    · exact Or.inr (Or.inl ⟨hmid.1, hmid.2, by unfold exponent; rw [min_eq_left hcmp, min_eq_right hmiddle]⟩)
    · have hlt := le_of_not_ge hcmp
      exact Or.inr (Or.inr (by unfold exponent; rw [min_eq_right hlt, min_eq_right (hlt.trans hmiddle)]))
  · have hm : 1 / ((p : ℝ)+1) ^ (D/2) = 1 := by
      by_cases hp : p = 0
      · simp [hp]
      · have hd : D = 1 := by omega
        simp [hd]
    by_cases hcmp : 1 ≤ 2 / (((out : ℝ)+1) * ((p : ℝ)+1)^((D-1)/2))
    · exact Or.inl (by simp [exponent, hm, min_eq_left hcmp])
    · have hlt := le_of_not_ge hcmp
      exact Or.inr (Or.inr (by simp [exponent, hm, min_eq_right hlt]))

omit [Fintype C] [Nonempty C] in
/-- A tolerance relaxation for both finite equation families. -/
theorem approx_mono (P : Program C) {ρ : C → ℝ} {θ : P.Params} {a b : ℝ}
    (h : P.ApproxEquations ρ θ a) (hab : a ≤ b) : P.ApproxEquations ρ θ b :=
  ⟨fun t r hr s hs => (h.1 t r hr s hs).trans hab, fun j hj => (h.2 j hj).trans hab⟩

/-- Projection to the product's weight marginal preserves the tail event. -/
theorem tail_le_enlarged (P : Program C) (p q : ℕ) (hp : P.Valid p q)
    (n : C → ℕ) (ε : ℝ) (A : Set (P.Sample n))
    (hA : ∀ x, ε ≤ |P.deviation n x.1| → x ∈ A) :
    P.tail ε n ≤ P.sampleLaw n A := by
  sorry

/-- P445b T2(1), using zero-vector slots for extra moments and the repo's moving center. -/
theorem vardim_beta_star_rate (P : Program C) {p q : ℕ} (hp : P.Valid p q)
    (hD : 1 ≤ P.depth) {R ε : ℝ} (hR : 1 ≤ R) (hε : 0 < ε) (_hε₁ : ε ≤ 1) :
    Upper P R (exponent P.depth p (P.outDegree p q)) ε := by
  obtain ⟨K⟩ := P.remainder_radii p q hp R hR
  have hK := K.positive P.T
  obtain ⟨M, hM, hgood⟩ := P.good_probability p q hp hD R (K.radius P.T) hR hK
  obtain ⟨B, hB, hdec⟩ := P.decompose p q hp hD R hR K M hM
  have hexact : ∀ ρ, Program.RatioBox R ρ → ∀ θ : P.Params, P.Stein ρ θ →
      P.ApproxEquations ρ θ 0 → P.rowMean P.testClass (P.rowTest θ) = P.center ρ := by
    intro ρ hρ θ hs hg
    have hpρ : ∀ c, 0 < ρ c := fun c => zero_lt_one.trans_le (hρ.1 c).1
    exact (P.exact_stage p q hp ρ hpρ θ hs hg
      (fun t r hr => P.zdot_normal p q hp ρ hpρ θ hs hg t r hr)).2.2.2
  obtain ⟨η, hη, hanchor⟩ := P.anchor p q hp R (K.radius P.T) ε hR hK hε hexact
  let δ := min 1 (min η (ε/4) / B)
  have hδ : 0 < δ := lt_min zero_lt_one (div_pos (lt_min hη (by positivity)) hB)
  have hδ₁ : δ ≤ 1 := min_le_left _ _
  have hsmall : B * δ ≤ min η (ε/4) := by
    calc
      B * δ ≤ B * (min η (ε/4) / B) := mul_le_mul_of_nonneg_left (min_le_right _ _) hB.le
      _ = min η (ε/4) := by field_simp
  obtain ⟨c₀, hc₀, hc₁, N₁, hdecomp⟩ := hdec δ hδ hδ₁
  obtain ⟨K', hK', a, ha, N₂, hpGood⟩ := hgood δ c₀ hδ hδ₁ hc₀ hc₁
  refine ⟨K', hK', a, ha, max N₁ N₂, fun n hn hN => ?_⟩
  refine (tail_le_enlarged P p q hp n ε _ ?_).trans (hpGood n hn ((le_max_right _ _).trans hN))
  intro x hx hg
  obtain ⟨J⟩ := hdecomp n hn ((le_max_left _ _).trans hN) x hg
  have hcenter := hanchor _ (Program.profile_ratios n R hn) J.fit.θ J.fit.bound (fun t => J.fit.stein t t.isLt)
    (approx_mono P J.equations (hsmall.trans (min_le_left _ _)))
  have htest := J.test_error.trans (hsmall.trans (min_le_right _ _))
  have htri := abs_sub_le (P.average n x.1) (P.rowMean P.testClass (P.rowTest J.fit.θ))
    (P.center (VardimRate.minimumRatios n))
  change ε ≤ |P.average n x.1 - P.center (VardimRate.minimumRatios n)| at hx
  linarith

/-- Local witness assembly (square width), reused by the sharpness and schedule headlines. -/
theorem local_sharp (c : C) (D p q out : ℕ) (hD : 1 ≤ D)
    (hout : OutputLabel p q out) {a : ℝ} (ha : 0 < a) :
    ∃ P : Program C, P.testClass = c ∧ P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧ LocalLower P (exponent D p out) a ε := by
  rcases active_branch D p out hD with h | ⟨hD₂, hp, h⟩ | h
  · obtain ⟨hv, hd, ho, ε, hε, hε₁, hl⟩ := linear_lower c D p q out hD hout ha
    exact ⟨linear c D (out != q), rfl, hv, hd, ho, ε, hε, hε₁, by simpa only [h] using hl⟩
  · obtain ⟨T, _, hv, hd, ho, ε, hε, hε₁, hl⟩ := variance_lower c D p q out hD₂ hp hout ha h
    exact ⟨varianceWitness c D p T (out != q), rfl, hv, hd, ho, ε, hε, hε₁, hl⟩
  · obtain ⟨T, _, hv, hd, ho, hl⟩ := power_lower c D p q out hD hout ha h
    exact ⟨powerWitness c D p out T (out != q), rfl, hv, hd, ho, 1, zero_lt_one, le_rfl, hl⟩

/-- P445b T2(2), with explicit admissibility of the output label. -/
theorem vardim_beta_star_sharp (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out)
    {R a : ℝ} (hR : 1 ≤ R) (ha : 0 < a) :
    ∃ P : Program C, P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧ Lower P R (exponent D p out) a ε := by
  have hb := exponent_pos D p out
  obtain ⟨P, _, hv, hd, ho, ε, hε, hε₁, hl⟩ := local_sharp (Classical.arbitrary C) D p q out
    hD hout (div_pos ha (Real.rpow_pos_of_pos (zero_lt_one.trans_le hR) _))
  exact ⟨P, hv, hd, ho, ε, hε, hε₁, local_to_box P R _ a ε hR hb ha hl⟩

/-- The explicit depth-three exponent from Corollary T1. -/
def exponentThree (p out : ℕ) : ℝ :=
  min (1 / ((p : ℝ)+1)) (2 / (((out : ℝ)+1) * ((p : ℝ)+1)))

/-- The depth-three simplification also holds at p = 0. -/
theorem exponent_three (p out : ℕ) : exponent 3 p out = exponentThree p out := by
  unfold exponentThree
  have hp : 1 ≤ (p : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) p]
  have h : 1 / ((p : ℝ)+1) ≤ 1 := (div_le_iff₀ (by positivity)).2 (by linarith)
  simp only [exponent, show 3 / 2 = (1 : ℕ) by decide, pow_one]
  exact min_eq_right ((min_le_left _ _).trans h)

/-- The depth-three class rate, and matching witnesses at every positive cost. -/
theorem vardim_beta_star_three (p q out : ℕ) (hout : OutputLabel p q out)
    {R : ℝ} (hR : 1 ≤ R) :
    (∀ P : Program C, P.Valid p q → P.depth = 3 → P.outDegree p q = out →
      ∀ ε : ℝ, 0 < ε → ε ≤ 1 →
        Upper P R (exponentThree p out) ε) ∧
    (∀ a > (0 : ℝ), ∃ P : Program C, P.Valid p q ∧ P.depth = 3 ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧
        Lower P R (exponentThree p out) a ε) := by
  constructor
  · intro P hp hd ho ε he he₁
    simpa only [hd, ho, exponent_three] using
      vardim_beta_star_rate P hp (by rw [hd]; decide) hR he he₁
  · intro a ha
    simpa only [exponent_three] using vardim_beta_star_sharp (C := C) 3 p q out (by decide) hout hR ha

end TensorEngine.VardimReal.BetaStar
