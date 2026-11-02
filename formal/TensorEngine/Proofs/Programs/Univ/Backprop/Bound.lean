/- Golikov–Yang K.6 for the program average `c = (1/n) Σ_i ψ(g^K_i)` (task 41, G10). By the adjoint identity
   (`dir_avg`) every scaled partial of `c` is `n⁻¹` times a scaled partial of `Y_κ = Σ_s σ_s ū^s x^s`, a tame family
   (rows of the program and of its backprogram), so all its moments are `O(n^{-q})` (`avg_spd_moment`). The cubic
   partial of `h(c)` is `h''' d₁³ + 3 h'' d₁ d₂ + h' d₃` for `d_j` the j-fold partials of `c`, hence has second moment
   `O(n⁻²)` (`third_spd_sq`). -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Moments
import TensorEngine.Proofs.Programs.Univ.Backprop.Adjoint

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M K : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {ψ : (Fin K → ℝ) → ℝ}

/-- `n · dir κ c`: the adjoint inputs `ū^s` times the program inputs `x^s`, over the uses of κ's matrix. -/
def adjointY (K : ℕ) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (ψ : (Fin K → ℝ) → ℝ) (n : ℕ) (κ : Idx M n) (W : Idx M n → ℝ) : ℝ :=
  ∑ s : Fin K, if mat s = κ.1 then σ s * (if tr s then uBar K mat tr σ φ ψ n s W κ.2.2
      * φ s (gvarsT mat tr σ φ n s W κ.2.1)
    else uBar K mat tr σ φ ψ n s W κ.2.1 * φ s (gvarsT mat tr σ φ n s W κ.2.2)) else 0

/-- The adjoint numerators `Y_κ` form a tame family. -/
theorem tame_adjointY (hφ : ∀ k, PolySmooth (φ k)) (hψ : PolySmooth ψ) (m : ℕ → ℝ) :
    Tame m (fun n (κ : Idx M n) W => adjointY K mat tr σ φ ψ n κ W) := by
  have hU : ∀ s : Fin K, Tame m (fun n (α : Fin n) W => uBar K mat tr σ φ ψ n s W α) := fun s =>
    row_tame (mat := matB K mat) (tr := trB K tr) (σ := σB K σ) (polySmooth_φB hφ hψ) m
      (polySmooth_φB hφ hψ (2 * K - 1 - s))
  have hX : ∀ s : Fin K, Tame m (fun n (α : Fin n) W => φ s (gvarsT mat tr σ φ n s W α)) := fun s =>
    row_tame hφ m (hφ s)
  have hterm : ∀ s : Fin K, Tame m (fun n (κ : Idx M n) W =>
      if mat s = κ.1 then σ s * (if tr s then uBar K mat tr σ φ ψ n s W κ.2.2
        * φ s (gvarsT mat tr σ φ n s W κ.2.1)
      else uBar K mat tr σ φ ψ n s W κ.2.1 * φ s (gvarsT mat tr σ φ n s W κ.2.2)) else 0) := fun s => by
    have hprod : Tame m (fun n (κ : Idx M n) W => if tr s then uBar K mat tr σ φ ψ n s W κ.2.2
        * φ s (gvarsT mat tr σ φ n s W κ.2.1)
      else uBar K mat tr σ φ ψ n s W κ.2.1 * φ s (gvarsT mat tr σ φ n s W κ.2.2)) := by
      cases tr s
      · exact ((hU s).reindex fun n (κ : Idx M n) => κ.2.1).mul ((hX s).reindex fun n (κ : Idx M n) => κ.2.2)
      · exact ((hU s).reindex fun n (κ : Idx M n) => κ.2.2).mul ((hX s).reindex fun n (κ : Idx M n) => κ.2.1)
    have := hprod.const_mul (C := |σ s|) (fun n (κ : Idx M n) => if mat s = κ.1 then σ s else 0) fun n κ => by
      split_ifs <;> simp
    convert this using 3
    split_ifs <;> simp
  have hunion := Tame.union_fin K hterm
  have hsum := (Tame.sum_fin K hunion).reindex fun n (κ : Idx M n) l => (κ, l)
  exact hsum

/-- **K.6.** Every moment of every scaled partial of `c` beyond the first is `O(n^{-q})`, uniformly in the width,
    the entry and the entry laws of the class. -/
theorem avg_spd_moment (hφ : ∀ k, PolySmooth (φ k)) (hψ : PolySmooth ψ) (m : ℕ → ℝ) (R q : ℕ) :
    ∃ C : ℝ, ∀ n, 1 ≤ n → ∀ ν : Idx M n → Measure ℝ, (∀ e, InClass m (ν e)) → ∀ (κ : Idx M n)
      (es : List (Idx M n)), es.length ≤ R →
      MomLe (prodLaw ν) (spd (κ :: es) (fun W => (∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n)) q (C / n ^ q) := by
  have hY := tame_adjointY (mat := mat) (tr := tr) (σ := σ) hφ hψ m
  obtain ⟨B, hB⟩ := hY.2 R q
  refine ⟨B, fun n hn ν hν κ es hes => ?_⟩
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have e : spd (κ :: es) (fun W => (∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n)
      = fun W => (n : ℝ)⁻¹ * spd es (adjointY K mat tr σ φ ψ n κ) W := by
    rw [spd, dir_avg hn (fun k => (hφ k).1) hψ.1 κ]
    exact spd_const_mul _ (hY.1 n κ) es
  rw [e]
  have := MomLe.const_mul (c := (n : ℝ)⁻¹) (C := (n : ℝ)⁻¹)
    (by rw [abs_of_pos (inv_pos.2 hn0)]) ((hY.1 n κ).spd es).continuous (hB n ν hν κ es hes)
  refine this.mono (le_of_eq ?_)
  rw [inv_pow, inv_mul_eq_div]

/-- The cubic partial of `h ∘ c` by the chain and product rules. -/
theorem spd_cubic {n : ℕ} {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) {c : (Idx M n → ℝ) → ℝ} (hc : ContDiff ℝ ∞ c)
    (κ : Idx M n) :
    spd [κ, κ, κ] (fun W => h (c W)) = fun W =>
      iteratedDeriv 3 h (c W) * dir κ c W ^ 3 + 3 * iteratedDeriv 2 h (c W) * dir κ c W * dir κ (dir κ c) W
        + deriv h (c W) * dir κ (dir κ (dir κ c)) W := by
  have h1 : ContDiff ℝ ∞ (deriv h) := (contDiff_infty_iff_deriv.1 hh).2
  have h2 : ContDiff ℝ ∞ (deriv (deriv h)) := (contDiff_infty_iff_deriv.1 h1).2
  have e2 : deriv (deriv h) = iteratedDeriv 2 h := by
    rw [iteratedDeriv_succ, iteratedDeriv_one]
  have e3 : deriv (iteratedDeriv 2 h) = iteratedDeriv 3 h := (iteratedDeriv_succ (n := 2)).symm
  have c1 : ContDiff ℝ ∞ fun W => deriv h (c W) := h1.comp hc
  have c2 : ContDiff ℝ ∞ fun W => deriv (deriv h) (c W) := h2.comp hc
  have c3 : ContDiff ℝ ∞ fun W => deriv (deriv h) (c W) * dir κ c W * dir κ c W :=
    (c2.mul (hc.dir κ)).mul (hc.dir κ)
  have d1 := dir_comp_real hh hc κ
  have d2 : dir κ (dir κ fun W => h (c W)) = fun W =>
      deriv (deriv h) (c W) * dir κ c W * dir κ c W + deriv h (c W) * dir κ (dir κ c) W := by
    rw [d1, dir_mul c1 (hc.dir κ), dir_comp_real h1 hc]
  show dir κ (dir κ (dir κ fun W => h (c W))) = _
  rw [d2, dir_add c3 (c1.mul ((hc.dir κ).dir κ)) κ, dir_mul (c2.mul (hc.dir κ)) (hc.dir κ),
    dir_mul c2 (hc.dir κ), dir_mul c1 ((hc.dir κ).dir κ), dir_comp_real h2 hc, dir_comp_real h1 hc, e2, e3]
  funext W
  ring

/-- **Cubic bound.** For `h` with derivatives of order 1 to 3 bounded, the second moment of the cubic scaled partial
    of `h(c)` in one entry is `O(n⁻²)`. -/
theorem third_spd_sq (hφ : ∀ k, PolySmooth (φ k)) (hψ : PolySmooth ψ) (m : ℕ → ℝ) {h : ℝ → ℝ}
    (hh : ContDiff ℝ ∞ h) {Ch : ℝ} (hCh : ∀ j, j ≤ 3 → ∀ x, |iteratedDeriv j h x| ≤ Ch) :
    ∃ C : ℝ, ∀ n, 1 ≤ n → ∀ ν : Idx M n → Measure ℝ, (∀ e, InClass m (ν e)) → ∀ κ : Idx M n,
      MomLe (prodLaw ν)
        (spd [κ, κ, κ] (fun W => h ((∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n))) 2 (C / n ^ 2) := by
  obtain ⟨C6, h6⟩ := avg_spd_moment (mat := mat) (tr := tr) (σ := σ) hφ hψ m 2 6
  obtain ⟨C4, h4⟩ := avg_spd_moment (mat := mat) (tr := tr) (σ := σ) hφ hψ m 2 4
  obtain ⟨C2, h2⟩ := avg_spd_moment (mat := mat) (tr := tr) (σ := σ) hφ hψ m 2 2
  refine ⟨3 * Ch ^ 2 * (|C6| + 9 / 2 * (|C4| + |C4|) + |C2|), fun n hn ν hν κ => ?_⟩
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hn1 : (1 : ℝ) ≤ n := Nat.one_le_cast.2 hn
  have := isProbabilityMeasure_prodLaw hν
  set c : (Idx M n → ℝ) → ℝ := fun W => (∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n with hc
  have hcd : ContDiff ℝ ∞ c := by
    refine ContDiff.div_const (ContDiff.sum fun i _ => hψ.1.comp (contDiff_pi.2 fun a => ?_)) _
    exact contDiff_gvarsT (fun k => (hφ k).1) K i a
  have bound : ∀ (q : ℕ) (C : ℝ), 2 ≤ q → C / n ^ q ≤ |C| / n ^ 2 := fun q C hq =>
    (div_le_div_of_nonneg_right (le_abs_self C) (by positivity)).trans
      (div_le_div_of_nonneg_left (abs_nonneg C) (by positivity) (pow_le_pow_right₀ hn1 hq))
  have m1 : MomLe (prodLaw ν) (dir κ c) 6 (C6 / n ^ 6) := h6 n hn ν hν κ [] (by simp)
  have m2 : MomLe (prodLaw ν) (dir κ c) 4 (C4 / n ^ 4) := h4 n hn ν hν κ [] (by simp)
  have m3 : MomLe (prodLaw ν) (dir κ (dir κ c)) 4 (C4 / n ^ 4) := h4 n hn ν hν κ [κ] (by simp)
  have m4 : MomLe (prodLaw ν) (dir κ (dir κ (dir κ c))) 2 (C2 / n ^ 2) := h2 n hn ν hν κ [κ, κ] (by simp)
  have hcont := ((hh.comp hcd).spd [κ, κ, κ]).continuous
  have hpt : ∀ W, |spd [κ, κ, κ] (fun W => h (c W)) W| ^ 2 ≤ 3 * Ch ^ 2 * (|dir κ c W| ^ 6
      + 9 / 2 * (|dir κ c W| ^ 4 + |dir κ (dir κ c) W| ^ 4) + |dir κ (dir κ (dir κ c)) W| ^ 2) := fun W => by
    rw [congrFun (spd_cubic hh hcd κ) W]
    set x := |dir κ c W|
    set y := |dir κ (dir κ c) W|
    set z := |dir κ (dir κ (dir κ c)) W|
    have hCh0 : 0 ≤ Ch := (abs_nonneg _).trans (hCh 0 (by norm_num) 0)
    have hx : 0 ≤ x := abs_nonneg _
    have hy : 0 ≤ y := abs_nonneg _
    have hz : 0 ≤ z := abs_nonneg _
    have hb : |iteratedDeriv 3 h (c W) * dir κ c W ^ 3 + 3 * iteratedDeriv 2 h (c W) * dir κ c W
        * dir κ (dir κ c) W + deriv h (c W) * dir κ (dir κ (dir κ c)) W| ≤ Ch * (x ^ 3 + 3 * (x * y) + z) := by
      have a3 := hCh 3 le_rfl (c W)
      have a2 := hCh 2 (by norm_num) (c W)
      have a1 : |deriv h (c W)| ≤ Ch := by simpa using hCh 1 (by norm_num) (c W)
      refine (abs_add_le _ _).trans ((add_le_add (abs_add_le _ _) le_rfl).trans ?_)
      simp only [abs_mul, abs_pow, mul_assoc, show |(3 : ℝ)| = 3 by norm_num]
      have : 0 ≤ x ^ 3 := by positivity
      have : 0 ≤ x * y := by positivity
      nlinarith [mul_le_mul_of_nonneg_right a3 (by positivity : 0 ≤ x ^ 3),
        mul_le_mul_of_nonneg_right a2 (by positivity : 0 ≤ x * y), mul_le_mul_of_nonneg_right a1 hz]
    have hs : (x ^ 3 + 3 * (x * y) + z) ^ 2 ≤ 3 * (x ^ 6 + 9 / 2 * (x ^ 4 + y ^ 4) + z ^ 2) := by
      nlinarith [sq_nonneg (x ^ 3 - 3 * (x * y)), sq_nonneg (x ^ 3 - z), sq_nonneg (3 * (x * y) - z),
        sq_nonneg (x ^ 2 - y ^ 2)]
    calc _ ≤ (Ch * (x ^ 3 + 3 * (x * y) + z)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hb 2
      _ = Ch ^ 2 * (x ^ 3 + 3 * (x * y) + z) ^ 2 := by ring
      _ ≤ Ch ^ 2 * (3 * (x ^ 6 + 9 / 2 * (x ^ 4 + y ^ 4) + z ^ 2)) := by gcongr
      _ = _ := by ring
  have i23 : Integrable (fun W => 9 / 2 * (|dir κ c W| ^ 4 + |dir κ (dir κ c) W| ^ 4)) (prodLaw ν) :=
    (m2.1.add m3.1).const_mul _
  have i123 : Integrable (fun W => |dir κ c W| ^ 6
      + 9 / 2 * (|dir κ c W| ^ 4 + |dir κ (dir κ c) W| ^ 4)) (prodLaw ν) := m1.1.add i23
  have i1234 : Integrable (fun W => |dir κ c W| ^ 6 + 9 / 2 * (|dir κ c W| ^ 4 + |dir κ (dir κ c) W| ^ 4)
      + |dir κ (dir κ (dir κ c)) W| ^ 2) (prodLaw ν) := i123.add m4.1
  refine MomLe.of_le hcont (i1234.const_mul _) hpt ?_
  rw [integral_const_mul, integral_add i123 m4.1, integral_add m1.1 i23, integral_const_mul,
    integral_add m2.1 m3.1]
  have b1 := m1.2.trans (bound 6 C6 (by norm_num))
  have b2 := m2.2.trans (bound 4 C4 (by norm_num))
  have b3 := m3.2.trans (bound 4 C4 (by norm_num))
  have b4 := m4.2.trans (bound 2 C2 le_rfl)
  have hA : 0 ≤ 3 * Ch ^ 2 := by positivity
  calc _ ≤ 3 * Ch ^ 2 * (|C6| / n ^ 2 + 9 / 2 * (|C4| / n ^ 2 + |C4| / n ^ 2) + |C2| / n ^ 2) := by gcongr
    _ = _ := by ring

end TensorEngine.Programs.Univ
