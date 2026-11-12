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

/-- **The tie.** `SiteOK` of the executed G-vars (crop_d √N g units) gives the site inequalities for `siteGrad`.
    PLAN. As `band_exec`, per k ∈ S: `hpad : padV N (topV m x_k) = x_k` (from `hpB`), `colOf G k = Ops.linearT (1/√N)
    (blk W (mat k)) x_k` (`gvarsT_col`, `gvarsT_restrict`, `xin_restr`, `hST`), `linearT_topBlk`; so for j : Fin d
    (j < N by `hdN`) siteGrad j = (√d)⁻¹ Γ ⟨j, _⟩ with Γ the third argument of `h`. Then with `sum_fin_swap`:
    Σ_j siteGrad j² = (Σ_j Γ j²)/d (Γ vanishes at j ≥ d), siteIn = Σ_k Σ_i x_k i² (`hδ` of `band_exec`),
    Σ_j topV d y j * siteGrad j = (Σ_j y j Γ j)/√d and Σ_j topV d y j² = Σ_j [j < d] y j². The three inequalities are
    `h`'s, the third divided by d. -/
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
  sorry

end TensorEngine.TransposeBounds
