import TensorEngine.Proofs.SinkhornSensitivity.Potential
import TensorEngine.Proofs.SinkhornSensitivity.FixedRatios
import TensorEngine.Proofs.SinkhornSensitivity.Interval
import TensorEngine.Proofs.SinkhornSensitivity.Balanced

open scoped BigOperators

namespace TensorEngine.SinkhornSensitivity

variable {n : ℕ}

/-- A common coordinate interval around a distinguished potential. -/
def InInterval (zstar : State n) (a b : ℝ) (z : State n) : Prop :=
  (∀ i, zstar.1 i + a ≤ z.1 i ∧ z.1 i ≤ zstar.1 i + b) ∧
  (∀ j, zstar.2 j + a ≤ z.2 j ∧ z.2 j ≤ zstar.2 j + b)

private lemma exp_logInput (hn : 1 ≤ n) (ε : ℝ) (Z : Fin n → Fin n → ℝ) (hε : 0 ≤ ε) :
    ∀ i j, Real.exp (logInput ε Z i j) = Ops.sinkhornSoftmax ε Z i j := by
  intro i j
  rw [logInput, Real.exp_log]
  simp only [Ops.sinkhornSoftmax]
  exact add_pos_of_pos_of_nonneg (by
    simp only [Ops.softmaxRow, Ops.exp_real, Ops.sumFin_eq_sum]
    apply div_pos (Real.exp_pos _)
    exact Finset.sum_pos (fun _ _ => Real.exp_pos _)
      ⟨⟨0, hn⟩, Finset.mem_univ _⟩) hε

/-- The regauged balanced scaling has balanced margins and row ratio at most `R²`. -/
theorem fixedStar_ratio (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε0 : 0 < ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H)
    (p q : Fin n → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ j, 0 < q j)
    (hrow : ∀ i, ∑ j, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε)
    (hcol : ∀ j, ∑ i, Ops.sinkhornSoftmax ε Z i j / (p i * q j) = 1 - ε) :
    let B := logInput ε Z
    let R := Real.exp (2 * H)
    let zstar : State n := (fun i => Real.log (p i), fun j => -Real.log (q j))
    (∀ i j k, scaled B zstar i j ≤ R ^ 2 * scaled B zstar i k) ∧
      (∀ i, ∑ j, scaled B zstar i j = 1 - ε) ∧
      (∀ j, ∑ i, scaled B zstar i j = 1 - ε) := by
  dsimp
  have hscaled (i j) :
      scaled (logInput ε Z) (fun i => Real.log (p i), fun j => -Real.log (q j)) i j =
        Ops.sinkhornSoftmax ε Z i j / (p i * q j) := by
    simp only [scaled]
    rw [show logInput ε Z i j - Real.log (p i) + -Real.log (q j) =
        logInput ε Z i j - (Real.log (p i) + Real.log (q j)) by ring,
      Real.exp_sub, Real.exp_add, exp_logInput hn ε Z hε0.le i j,
      Real.exp_log (hp i), Real.exp_log (hq j)]
  refine ⟨?_, ?_, ?_⟩
  · intro i j k
    rw [hscaled, hscaled]
    have hA := TensorEngine.sinkhornSoftmax_row_ratio ε H Z hε0.le hZ i k j
    have hqrat := fixed_q_ratio hn ε H Z hε0.le hε1 hZ p q hp hq hrow hcol k j
    have hA0 : 0 < Ops.sinkhornSoftmax ε Z i k := by
      rw [← exp_logInput hn ε Z hε0.le i k]
      exact Real.exp_pos _
    have hR : 0 < Real.exp (2 * H) := Real.exp_pos _
    rw [show Real.exp (2 * H) ^ 2 *
        (Ops.sinkhornSoftmax ε Z i k / (p i * q k)) =
        (Real.exp (2 * H) ^ 2 * Ops.sinkhornSoftmax ε Z i k) /
          (p i * q k) by ring]
    apply (div_le_div_iff₀ (mul_pos (hp i) (hq j)) (mul_pos (hp i) (hq k))).2
    have hm := mul_le_mul hA hqrat (hq k).le
      (mul_nonneg hR.le hA0.le)
    nlinarith [hp i]
  · intro i
    simpa only [hscaled] using hrow i
  · intro j
    simpa only [hscaled] using hcol j

/-- Executed Sinkhorn potentials stay in one explicit invariant interval. -/
theorem executed_interval (hn : 1 ≤ n) (ε H : ℝ) (Z : Fin n → Fin n → ℝ)
    (hε0 : 0 < ε) (hε1 : ε < 1) (hZ : ∀ i j, |Z i j| ≤ H) :
    let B := logInput ε Z
    let R := Real.exp (2 * H)
    let D := Real.log R + max (-Real.log (1 - ε)) (Real.log (1 + ε * R))
    let h := (1 - ε) * Real.exp (-D)
    ∃ zstar a b, a ≤ b ∧ a ≤ 0 ∧ 0 ≤ b ∧ b - a ≤ D ∧ sweep ε B zstar = zstar ∧
      rowPot ε B zstar.1 zstar.2 = zstar.1 ∧
      InInterval zstar a b (initPot ε B) ∧
      (∀ k, InInterval zstar a b (pot ε B k)) ∧
      (∀ k, InInterval zstar a b
        (rowPot ε B (pot ε B k).1 (pot ε B k).2, (pot ε B k).2)) ∧
      (∀ z, InInterval zstar a b z →
        (∀ i, h ≤ ∑ j, scaled B z i j) ∧
        (∀ j, h ≤ ∑ i, scaled B z i j) ∧
        ∀ i j, h / (n * R ^ 2) ≤ scaled B z i j ∧
          scaled B z i j ≤ (1 - ε) * Real.exp D * R ^ 2 / n) := by
  dsimp
  let A := Ops.sinkhornSoftmax ε Z
  let B := logInput ε Z
  let R := Real.exp (2 * H)
  let D := Real.log R + max (-Real.log (1 - ε)) (Real.log (1 + ε * R))
  have hA : ∀ i j, 0 < A i j := by
    intro i j
    dsimp [A]
    rw [← exp_logInput hn ε Z hε0.le i j]
    exact Real.exp_pos _
  obtain ⟨p0, q0, hp0, hq0, hr0, hc0⟩ :=
    balanced_scaling hn A hA (1 - ε) (sub_pos.mpr hε1)
  obtain ⟨p, q, hp, hq, hr, hc, hpR⟩ :=
    fixed_regauge hn ε H Z hε0.le hε1 hZ p0 q0 hp0 hq0 hr0 hc0
  have hne : (Finset.univ : Finset (Fin n)).Nonempty :=
    ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  obtain ⟨m, -, hm⟩ := Finset.exists_min_image Finset.univ p hne
  let c := 1 / p m
  let p' := fun i => c * p i
  let q' := fun j => q j / c
  have hcpos : 0 < c := one_div_pos.mpr (hp m)
  have hp' : ∀ i, 0 < p' i := fun i => mul_pos hcpos (hp i)
  have hq' : ∀ j, 0 < q' j := fun j => div_pos (hq j) hcpos
  have hprod (i j) : p' i * q' j = p i * q j := by
    dsimp [p', q', c]
    field_simp [(hp m).ne']
  have hr' : ∀ i, ∑ j, Ops.sinkhornSoftmax ε Z i j / (p' i * q' j) = 1 - ε := by
    intro i; simpa only [hprod] using hr i
  have hc' : ∀ j, ∑ i, Ops.sinkhornSoftmax ε Z i j / (p' i * q' j) = 1 - ε := by
    intro j; simpa only [hprod] using hc j
  have hpR' : ∀ i, 1 ≤ p' i ∧ p' i ≤ R := by
    intro i
    dsimp [p', c]
    rw [one_div_mul_eq_div]
    constructor
    · exact (one_le_div (hp m)).mpr (hm i (Finset.mem_univ i))
    · exact (div_le_iff₀ (hp m)).mpr (by
        exact (hpR i).2.trans
          (le_mul_of_one_le_right (by positivity) (hpR m).1))
  have hpm : p' m = 1 := by simp [p', c, (hp m).ne']
  let zstar : State n := (fun i => Real.log (p' i), fun j => -Real.log (q' j))
  have hR : 1 ≤ R := by
    dsimp [R]
    exact Real.one_le_exp (by
      have := hZ ⟨0, hn⟩ ⟨0, hn⟩
      linarith [abs_nonneg (Z ⟨0, hn⟩ ⟨0, hn⟩)])
  have hqR := fixed_q_bounds hn ε H Z hε0.le hε1 hZ p' q' hp' hq' hr' hc' hpR'
  have hs := softmax_col_floor hn ε H Z hε0.le hε1 hZ
  have hi := initial_interval hn ε hε0 hε1 B p' q' hp' hq' R hR (by simpa [R] using hpR')
    (by simpa [B, R, exp_logInput hn ε Z hε0.le] using hqR)
    (by simpa [B, R, exp_logInput hn ε Z hε0.le] using hs)
  obtain ⟨a, b, hab, habD, hirow, hicol⟩ := hi
  have hbal :
      (∀ i, ∑ j, Real.exp (B i j) / (p' i * q' j) = 1 - ε) ∧
      (∀ j, ∑ i, Real.exp (B i j) / (p' i * q' j) = 1 - ε) := by
    constructor
    · simpa [B, exp_logInput hn ε Z hε0.le] using hr'
    · simpa [B, exp_logInput hn ε Z hε0.le] using hc'
  have hfix := sweep_fixed ε B hε0.le hε1 p' q' hp' hq' hbal
  have hrowfix := rowPot_fixed ε B hε0.le hε1 p' q' hp' hq' hbal
  have hhalf : (rowPot ε B zstar.1 zstar.2, zstar.2) = zstar := by
    exact Prod.ext hrowfix rfl
  have hit := pot_interval_invariant ε B hε0.le zstar a b hab hfix hhalf
    ⟨fun i => (hirow i).1, fun j => (hicol j).1⟩
    ⟨fun i => (hirow i).2, fun j => (hicol j).2⟩
  have hstar := fixedStar_ratio hn ε H Z hε0 hε1 hZ p' q' hp' hq' hr' hc'
  have ha0 : a ≤ 0 := by
    have := (hirow m).1
    simpa [zstar, initPot, hpm] using this
  have hb0 : 0 ≤ b := by
    have := (hirow m).2
    simpa [zstar, initPot, hpm] using this
  refine ⟨zstar, a, b, hab, ha0, hb0, habD, hfix, hrowfix, ⟨hirow, hicol⟩, ?_, ?_, ?_⟩
  · intro k
    exact ⟨fun i => ⟨(hit k).1.1 i, (hit k).2.1 i⟩,
      fun j => ⟨(hit k).1.2 j, (hit k).2.2 j⟩⟩
  · intro k
    have hh := row_interval_invariant ε B hε0.le (pot ε B k) zstar a b hhalf
      (hit k).1 (hit k).2
    exact ⟨fun i => ⟨hh.1.1 i, hh.2.1 i⟩,
      fun j => ⟨hh.1.2 j, hh.2.2 j⟩⟩
  · intro z hz
    have hm := interval_marginals B z zstar a b D ε hz.1 hz.2 habD hstar.2.1 hstar.2.2
    refine ⟨hm.1, hm.2, ?_⟩
    exact interval_entry_bounds hn ε hε1 B z zstar a b D R hR hz.1 hz.2 habD
      hstar.2.1 hstar.1

/-- A coordinate interval is closed under line segments. -/
theorem interval_convex (zstar : State n) (a b : ℝ) (z z' : State n)
    (hz : InInterval zstar a b z) (hz' : InInterval zstar a b z') :
    ∀ s ∈ Set.Icc (0 : ℝ) 1,
      InInterval zstar a b
        ((fun i => z'.1 i + s * (z.1 i - z'.1 i)),
          fun j => z'.2 j + s * (z.2 j - z'.2 j)) := by
  intro s hs
  have hs0 : 0 ≤ s := hs.1
  have hs1 : 0 ≤ 1 - s := by linarith [hs.2]
  constructor
  · intro i
    constructor
    · have h1 := mul_le_mul_of_nonneg_left (hz'.1 i).1 hs1
      have h2 := mul_le_mul_of_nonneg_left (hz.1 i).1 hs0
      nlinarith
    · have h1 := mul_le_mul_of_nonneg_left (hz'.1 i).2 hs1
      have h2 := mul_le_mul_of_nonneg_left (hz.1 i).2 hs0
      nlinarith
  · intro j
    constructor
    · have h1 := mul_le_mul_of_nonneg_left (hz'.2 j).1 hs1
      have h2 := mul_le_mul_of_nonneg_left (hz.2 j).1 hs0
      nlinarith
    · have h1 := mul_le_mul_of_nonneg_left (hz'.2 j).2 hs1
      have h2 := mul_le_mul_of_nonneg_left (hz.2 j).2 hs0
      nlinarith

#print axioms fixedStar_ratio
#print axioms executed_interval
#print axioms interval_convex

end TensorEngine.SinkhornSensitivity
