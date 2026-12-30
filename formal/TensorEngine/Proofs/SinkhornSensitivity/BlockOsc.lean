import TensorEngine.Proofs.SinkhornSensitivity.Defs
import TensorEngine.Proofs.Dobrushin
/-! Oscillation estimate for the two-block Jacobian. -/

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

private lemma stochastic_bounds {n : ℕ} (R : Fin n → Fin n → ℝ) (v : Fin n → ℝ)
    (lo hi : ℝ) (hR0 : ∀ i j, 0 ≤ R i j) (hR1 : ∀ i, ∑ j, R i j = 1)
    (hv : ∀ j, lo ≤ v j ∧ v j ≤ hi) :
    ∀ i, lo ≤ ∑ j, R i j * v j ∧ ∑ j, R i j * v j ≤ hi := by
  intro i
  constructor
  · calc
      lo = ∑ j, R i j * lo := by rw [← Finset.sum_mul, hR1 i, one_mul]
      _ ≤ _ := Finset.sum_le_sum fun j _ ↦
        mul_le_mul_of_nonneg_left (hv j).1 (hR0 i j)
  · calc
      _ ≤ ∑ j, R i j * hi := Finset.sum_le_sum fun j _ ↦
        mul_le_mul_of_nonneg_left (hv j).2 (hR0 i j)
      _ = hi := by rw [← Finset.sum_mul, hR1 i, one_mul]

/-- A damped row block followed by a damped column block contracts oscillation. -/
theorem block_jacobian_osc {n : ℕ} (τ a d : ℝ) (P Q : Fin n → Fin n → ℝ) (α β vx vy : Fin n → ℝ) (hτ1 : τ ≤ 1) (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hP0 : ∀ i j, 0 ≤ P i j) (hP1 : ∀ i, ∑ j, P i j = 1) (htv : ∀ i k, ∑ j, max (P i j - P k j) 0 ≤ τ) (hQ0 : ∀ j i, 0 ≤ Q j i) (hQ1 : ∀ j, ∑ i, Q j i = 1) (hα : ∀ i, 0 ≤ α i ∧ α i ≤ a) (hβ : ∀ j, 0 ≤ β j ∧ β j ≤ a) (hv : OscLe (vx, vy) d) :
   OscLe (fun i => α i * vx i + (1 - α i) * ∑ j, P i j * vy j,
          fun j => β j * vy j + (1 - β j) * ∑ i, Q j i * (α i * vx i + (1 - α i) * ∑ l, P i l * vy l))
         ((1 - (1 - a) ^ 2 * (1 - τ)) * d) := by
  classical
  by_cases hn : Nonempty (Fin n)
  · haveI : Nonempty (Fin n) := hn
    let z : Fin n ⊕ Fin n → ℝ := Sum.elim vx vy
    obtain ⟨s, -, hs⟩ := Finset.exists_min_image Finset.univ z Finset.univ_nonempty
    let m := z s
    have hm (t : Fin n ⊕ Fin n) : m ≤ z t := hs t (Finset.mem_univ t)
    have hd : 0 ≤ d := le_trans (abs_nonneg (z s - z s)) (hv s s)
    have hz (t : Fin n ⊕ Fin n) : 0 ≤ z t - m ∧ z t - m ≤ d := by
      constructor
      · exact sub_nonneg.mpr (hm t)
      · have h := hv t s
        rw [abs_of_nonneg (sub_nonneg.mpr (hm t))] at h
        exact h
    let x : Fin n → ℝ := fun i ↦ vx i - m
    let y : Fin n → ℝ := fun j ↦ vy j - m
    have hx (i : Fin n) : 0 ≤ x i ∧ x i ≤ d := hz (Sum.inl i)
    have hy (j : Fin n) : 0 ≤ y j ∧ y j ≤ d := hz (Sum.inr j)
    let u : Fin n → ℝ := fun i ↦ ∑ j, P i j * y j
    have hu01 : ∀ i, 0 ≤ u i ∧ u i ≤ d :=
      stochastic_bounds P y 0 d hP0 hP1 hy
    obtain ⟨r, -, hr⟩ := Finset.exists_min_image Finset.univ u Finset.univ_nonempty
    let c := min (u r) (d - τ * d)
    have htd : τ * d ≤ d := by simpa using mul_le_mul_of_nonneg_right hτ1 hd
    have hc0 : 0 ≤ c := le_min (hu01 r).1 (sub_nonneg.mpr htd)
    have hc (i : Fin n) : c ≤ u i :=
      le_trans (min_le_left _ _) (hr i (Finset.mem_univ i))
    have huc (i : Fin n) : u i ≤ c + τ * d := by
      have ht : Chain.delta P ≤ τ := Chain.delta_le_iff.mpr htv
      have hyosc : Chain.osc y ≤ d := Chain.osc_le_iff.mpr fun j l ↦ by
        rw [abs_le]; constructor <;> linarith [(hy j).1, (hy j).2, (hy l).1, (hy l).2]
      have hosc := Chain.osc_le_iff.mp ((Chain.dobrushin hP1 y).trans
        (mul_le_mul ht hyosc (Chain.osc_nonneg y) ((Chain.delta_nonneg P).trans ht))) i r
      change |u i - u r| ≤ τ * d at hosc
      have hir : 0 ≤ u i - u r := sub_nonneg.mpr (hr i (Finset.mem_univ i))
      rw [abs_of_nonneg hir] at hosc
      by_cases hcase : u r ≤ d - τ * d
      · rw [show c = u r by simp [c, hcase]]
        linarith
      · rw [show c = d - τ * d by simp [c, le_of_not_ge hcase]]
        linarith [(hu01 i).2]
    have hcD : c + τ * d ≤ d := by
      have h := min_le_right (u r) (d - τ * d)
      dsimp [c]
      linarith
    let xp : Fin n → ℝ := fun i ↦ α i * x i + (1 - α i) * u i
    let L := (1 - a) * c
    let U := (1 - a) * (c + τ * d) + a * d
    have hxp (i : Fin n) : L ≤ xp i ∧ xp i ≤ U := by
      have hai := hα i
      have h1a : 0 ≤ 1 - α i := by linarith
      have h1A : 0 ≤ 1 - a := by linarith
      constructor
      · dsimp [xp, L]
        nlinarith [mul_nonneg hai.1 (hx i).1,
          mul_le_mul_of_nonneg_right (hc i) h1a,
          mul_le_mul_of_nonneg_right hai.2 hc0]
      · dsimp [xp, U]
        have hgap : 0 ≤ d - (c + τ * d) := sub_nonneg.mpr hcD
        calc
          α i * x i + (1 - α i) * u i ≤ α i * d + (1 - α i) * (c + τ * d) :=
            add_le_add (mul_le_mul_of_nonneg_left (hx i).2 hai.1)
              (mul_le_mul_of_nonneg_left (huc i) h1a)
          _ ≤ (1 - a) * (c + τ * d) + a * d := by
            nlinarith [mul_le_mul_of_nonneg_right hai.2 hgap]
    let w : Fin n → ℝ := fun j ↦ ∑ i, Q j i * xp i
    have hw : ∀ j, L ≤ w j ∧ w j ≤ U :=
      stochastic_bounds Q xp L U hQ0 hQ1 hxp
    let yp : Fin n → ℝ := fun j ↦ β j * y j + (1 - β j) * w j
    let LL := (1 - a) ^ 2 * c
    let UU := (1 - a) ^ 2 * (c + τ * d) + (1 - (1 - a) ^ 2) * d
    have hxp' (i : Fin n) : LL ≤ xp i ∧ xp i ≤ UU := by
      have h1A : 0 ≤ 1 - a := by linarith
      have := hxp i
      dsimp [LL, UU, L, U] at *
      constructor <;> nlinarith [mul_nonneg h1A hc0,
        mul_nonneg h1A (sub_nonneg.mpr hcD), mul_nonneg ha0 (sub_nonneg.mpr hcD)]
    have hyp' (j : Fin n) : LL ≤ yp j ∧ yp j ≤ UU := by
      have hbj := hβ j
      have h1b : 0 ≤ 1 - β j := by linarith
      have h1A : 0 ≤ 1 - a := by linarith
      have hwj := hw j
      dsimp [yp, LL, UU, L, U] at *
      constructor
      · nlinarith [mul_nonneg hbj.1 (hy j).1,
          mul_le_mul_of_nonneg_right hwj.1 h1b,
          mul_nonneg h1A hc0]
      · have hraw : β j * y j + (1 - β j) * w j ≤
            β j * d + (1 - β j) * U :=
          add_le_add (mul_le_mul_of_nonneg_left (hy j).2 hbj.1)
            (mul_le_mul_of_nonneg_left hwj.2 h1b)
        dsimp [U] at hraw
        have hUd : (1 - a) * (c + τ * d) + a * d ≤ d := by
          nlinarith [mul_nonneg h1A (sub_nonneg.mpr hcD)]
        nlinarith [mul_le_mul_of_nonneg_right hbj.2
          (sub_nonneg.mpr hUd)]
    intro p q
    have hout (t : Fin n ⊕ Fin n) : LL ≤ Sum.elim xp yp t ∧ Sum.elim xp yp t ≤ UU := by
      cases t with
      | inl i => exact hxp' i
      | inr j => exact hyp' j
    have hp := hout p
    have hq := hout q
    have hwidth : UU - LL = (1 - (1 - a) ^ 2 * (1 - τ)) * d := by
      dsimp [UU, LL]
      ring
    have hpair : |Sum.elim xp yp p - Sum.elim xp yp q| ≤ UU - LL := by
      rw [abs_le]
      constructor <;> linarith
    rw [hwidth] at hpair
    let xo : Fin n → ℝ := fun i ↦ α i * vx i + (1 - α i) * ∑ j, P i j * vy j
    let yo : Fin n → ℝ := fun j ↦ β j * vy j + (1 - β j) * ∑ i, Q j i * xo i
    have hxo (i : Fin n) : xo i = xp i + m := by
      dsimp [xo, xp, u, x, y]
      simp_rw [mul_sub]
      rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hP1]
      ring
    have hyo (j : Fin n) : yo j = yp j + m := by
      dsimp [yo, yp, w]
      simp_rw [hxo]
      simp only [mul_add, Finset.sum_add_distrib, Finset.mul_sum,
        ← Finset.sum_mul, hQ1]
      ring
    change |Sum.elim xo yo p - Sum.elim xo yo q| ≤ _
    cases p <;> cases q <;> simp only [Sum.elim_inl, Sum.elim_inr, hxo, hyo] at hpair ⊢ <;>
      simpa only [add_sub_add_right_eq_sub] using hpair
  · simp only [not_nonempty_iff] at hn
    simp_all [OscLe]


end TensorEngine.SinkhornSensitivity
