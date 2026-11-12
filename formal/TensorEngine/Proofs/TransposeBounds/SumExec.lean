/- P51 §4.5 on the executed ops: a site's input energy and summed transposed vector through `Ops.linearT` on the
   top-left blocks (`siteIn`, `siteGrad`), and the tie from the padded program's `SiteOK` to them (`site_exec`). -/
import TensorEngine.Proofs.TransposeBounds.Program
import TensorEngine.Proofs.TransposeBounds.SumBound

open Finset
open TensorEngine.Programs (cls blk Idx)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- D_v = Σ_{k∈S} ‖δ_k‖², δ_k the first m_w coordinates of the executed input of the transposed use k. -/
def siteIn (m : Fin M → ℕ) (S : Finset (Fin K)) (W : Idx M N → ℝ) : ℝ :=
  ∑ k ∈ S, ∑ i, topV (m (mat k)) (xin X (gvarsT mat tr X N K W) k) i ^ 2

/-- g_v = Σ_{k∈S} T_wᵀ δ_k: the sum over the site's transposed uses of `Ops.linearT (1/√d)` on the top-left
    m_w × d block of their matrices. -/
def siteGrad (m : Fin M → ℕ) (d : ℕ) (S : Finset (Fin K)) (W : Idx M N → ℝ) : Fin d → ℝ := fun j =>
  ∑ k ∈ S, Ops.linearT (1 / √d) (topBlk (m (mat k)) d (blk W (mat k)))
    (topV (m (mat k)) (xin X (gvarsT mat tr X N K W) k)) j

/-- **The tie.** `SiteOK` of the executed G-vars (crop_d √N g units) gives the site inequalities for `siteGrad`. -/
theorem site_exec (W : Idx M N → ℝ) (S : Finset (Fin K)) (m : Fin M → ℕ) {d : ℕ} (hd : 0 < d) (hdN : d ≤ N)
    (hST : ∀ k ∈ S, tr k = true)
    (hpB : ∀ k ∈ S, ∀ i : Fin N, m (mat k) ≤ (i : ℕ) → xin X (gvarsT mat tr X N K W) k i = 0)
    {a : ℕ} {ε R : ℝ}
    (h : SiteOK ε R d (∑ k ∈ S, ∑ i, xin X (gvarsT mat tr X N K W) k i ^ 2) (xin X (gvarsT mat tr X N K W) a)
      (fun j => ∑ k ∈ S, if (j : ℕ) < d then √N * colOf (gvarsT mat tr X N K W) k j else 0)) :
    (1 - ε) * siteIn mat tr X m S W ≤ ∑ j, siteGrad mat tr X m d S W j ^ 2 ∧
      ∑ j, siteGrad mat tr X m d S W j ^ 2 ≤ (1 + R + ε) * siteIn mat tr X m S W ∧
      (∑ j, topV d (xin X (gvarsT mat tr X N K W) a) j * siteGrad mat tr X m d S W j) ^ 2
        ≤ (1 - (1 - ε) / (1 + R)) * (∑ j, topV d (xin X (gvarsT mat tr X N K W) a) j ^ 2)
          * ∑ j, siteGrad mat tr X m d S W j ^ 2 := by
  set G := gvarsT mat tr X N K W
  set y := xin X G a
  set Γ : Fin N → ℝ := fun j => ∑ k ∈ S, if (j : ℕ) < d then √N * colOf G k j else 0
  have huse (k : Fin K) (hk : k ∈ S) (j : Fin d) :
      Ops.linearT (1 / √d) (topBlk (m (mat k)) d (blk W (mat k)))
        (topV (m (mat k)) (xin X G k)) j
        = (√N * colOf G k ⟨j, lt_of_lt_of_le j.isLt hdN⟩) / √d := by
    set x := xin X G k
    have hxB : ∀ i : Fin N, m (mat k) ≤ (i : ℕ) → x i = 0 := hpB k hk
    have hpad : padV N (topV (m (mat k)) x) = x := funext fun i => by
      by_cases hi : (i : ℕ) < m (mat k)
      · simp [padV, topV, hi]
      · simp [padV, hi, hxB i (not_lt.1 hi)]
    have hg : colOf G k = Ops.linearT (1 / √N) (blk W (mat k)) x := by
      funext i
      simp only [colOf, dite_eq_left k.isLt]
      show gvarsT mat tr X N K W i ⟨k, k.isLt⟩ = _
      rw [gvarsT_col mat tr X W k.isLt i, ite_eq_left (hST k hk),
        ← gvarsT_restrict mat tr X W k.isLt.le, xin_restr X k.isLt.le G le_rfl]
    change Ops.linearT (1 / √d) (topBlk (m (mat k)) d (blk W (mat k)))
      (topV (m (mat k)) x) j = _
    rw [linearT_topBlk, hpad, ← hg]
    simp only [Pi.smul_apply, smul_eq_mul, topV, dite_eq_left (lt_of_lt_of_le j.isLt hdN)]
    rw [Real.sqrt_div (Nat.cast_nonneg N)]
    ring
  have hgrad (j : Fin d) :
      siteGrad mat tr X m d S W j = Γ ⟨j, lt_of_lt_of_le j.isLt hdN⟩ / √d := by
    calc
      siteGrad mat tr X m d S W j
          = ∑ k ∈ S, (√N * colOf G k ⟨j, lt_of_lt_of_le j.isLt hdN⟩) / √d :=
        sum_congr rfl fun k hk => huse k hk j
      _ = (∑ k ∈ S, √N * colOf G k ⟨j, lt_of_lt_of_le j.isLt hdN⟩) / √d := by
        rw [sum_div]
      _ = Γ ⟨j, lt_of_lt_of_le j.isLt hdN⟩ / √d := by
        simp only [Γ, ite_eq_left j.isLt]
  have hδ : siteIn mat tr X m S W = ∑ k ∈ S, ∑ i, xin X G k i ^ 2 := by
    refine sum_congr rfl fun k hk => ?_
    set x := xin X G k
    have hxB : ∀ i : Fin N, m (mat k) ≤ (i : ℕ) → x i = 0 := hpB k hk
    have hs := sum_fin_swap (m (mat k)) N fun i => if h : i < N then x ⟨i, h⟩ ^ 2 else 0
    convert hs using 1
    · refine sum_congr rfl fun i _ => ?_
      by_cases hi : (i : ℕ) < N
      · simp [topV, hi]
      · simp [topV, hi]
    · refine sum_congr rfl fun i _ => ?_
      by_cases hi : (i : ℕ) < m (mat k)
      · simp [hi]
      · simp [hi, hxB i (not_lt.1 hi)]
  have hswap (f : Fin N → ℝ) :
      ∑ j : Fin d, f ⟨j, lt_of_lt_of_le j.isLt hdN⟩
        = ∑ j : Fin N, if (j : ℕ) < d then f j else 0 := by
    have hs := sum_fin_swap d N fun j => if hj : j < N then f ⟨j, hj⟩ else 0
    calc
      _ = ∑ j : Fin d, if (j : ℕ) < N then
          (if hj : (j : ℕ) < N then f ⟨j, hj⟩ else 0) else 0 := by
        refine sum_congr rfl fun j _ => ?_
        simp only [ite_eq_left (lt_of_lt_of_le j.isLt hdN),
          dite_eq_left (lt_of_lt_of_le j.isLt hdN)]
      _ = _ := by
        rw [hs]
        refine sum_congr rfl fun j _ => ?_
        by_cases hj : (j : ℕ) < d
        · simp only [ite_eq_left hj, dite_eq_left j.isLt]
        · simp only [ite_eq_right hj]
  have hΓ0 (j : Fin N) (hj : d ≤ (j : ℕ)) : Γ j = 0 := by
    simp [Γ, not_lt.2 hj]
  have hΓsq : ∑ j : Fin d, Γ ⟨j, lt_of_lt_of_le j.isLt hdN⟩ ^ 2 = ∑ j, Γ j ^ 2 := by
    rw [hswap (fun j => Γ j ^ 2)]
    refine sum_congr rfl fun j _ => ?_
    by_cases hj : (j : ℕ) < d
    · rw [ite_eq_left hj]
    · simp [hj, hΓ0 j (not_lt.1 hj)]
  have henergy : ∑ j, siteGrad mat tr X m d S W j ^ 2 = (∑ j, Γ j ^ 2) / d := by
    calc
      _ = ∑ j : Fin d, Γ ⟨j, lt_of_lt_of_le j.isLt hdN⟩ ^ 2 / d := by
        refine sum_congr rfl fun j _ => ?_
        rw [hgrad j, div_pow, Real.sq_sqrt (Nat.cast_nonneg d)]
      _ = (∑ j : Fin d, Γ ⟨j, lt_of_lt_of_le j.isLt hdN⟩ ^ 2) / d := by
        rw [sum_div]
      _ = _ := by rw [hΓsq]
  have hdot : (∑ j, topV d y j * siteGrad mat tr X m d S W j) = (∑ j, y j * Γ j) / √d := by
    calc
      _ = ∑ j : Fin d,
          (y ⟨j, lt_of_lt_of_le j.isLt hdN⟩ * Γ ⟨j, lt_of_lt_of_le j.isLt hdN⟩) / √d := by
        refine sum_congr rfl fun j _ => ?_
        rw [hgrad j]
        simp only [topV, dite_eq_left (lt_of_lt_of_le j.isLt hdN)]
        ring
      _ = (∑ j : Fin d,
          y ⟨j, lt_of_lt_of_le j.isLt hdN⟩ * Γ ⟨j, lt_of_lt_of_le j.isLt hdN⟩) / √d := by
        rw [sum_div]
      _ = _ := by
        rw [hswap (fun j => y j * Γ j)]
        congr 1
        refine sum_congr rfl fun j _ => ?_
        by_cases hj : (j : ℕ) < d
        · rw [ite_eq_left hj]
        · simp [hj, hΓ0 j (not_lt.1 hj)]
  have hy : ∑ j, topV d y j ^ 2 = ∑ j : Fin N, if (j : ℕ) < d then y j ^ 2 else 0 := by
    calc
      _ = ∑ j : Fin d, y ⟨j, lt_of_lt_of_le j.isLt hdN⟩ ^ 2 := by
        refine sum_congr rfl fun j _ => ?_
        simp only [topV, dite_eq_left (lt_of_lt_of_le j.isLt hdN)]
      _ = _ := hswap (fun j => y j ^ 2)
  change SiteOK ε R d (∑ k ∈ S, ∑ i, xin X G k i ^ 2) y Γ at h
  unfold SiteOK at h
  rw [hδ, henergy]
  refine ⟨h.1, h.2.1, ?_⟩
  rw [hdot, div_pow, Real.sq_sqrt (Nat.cast_nonneg d), hy, ← mul_div_assoc]
  exact div_le_div_of_nonneg_right h.2.2 (Nat.cast_nonneg d)

end TensorEngine.TransposeBounds
