/- P51 §4.5 (the sum lemma, 1B's companion) on the executed program: at every site, the sum of the transposed vectors
   of distinct certified sources, globally ordered (every forward use of every consumer before every transposed use of
   any), does not cancel: with probability ≥ 1 − δ, simultaneously over the sites,
   (1 − ε) D ≤ ‖g‖² ≤ (1 + R + ε) D (D = Σ ‖δ_k‖², R = Σ m_k / d), and g has radial share at most
   1 − (1 − ε)/(1 + R) along any vector every consumer reads forward. Route: the executed event is an event on the
   answers (`ansR_law`), per-source and per-site Gram events (`table_tail`), `site_resampled`, a union bound. -/
import TensorEngine.Proofs.TransposeBounds.Program
import TensorEngine.Proofs.TransposeBounds.SumEvent

open Finset MeasureTheory
open TensorEngine.Programs (cls blk matsLaw Idx)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- The site's cotangent g = Σ_{k∈S} y_k, y_k = `Ops.linearT (1/√d)` of the m_k × d block on δ_k. -/
def siteGrad (m : Fin M → ℕ) (d : ℕ) (S : Finset (Fin K)) (W : Idx M N → ℝ) : Fin d → ℝ :=
  ∑ k ∈ S, Ops.linearT (1 / √d) (topBlk (m (mat k)) d (blk W (mat k)))
    (topV (m (mat k)) (xin X (gvarsT mat tr X N K W) k))

/-- D = Σ_{k∈S} ‖δ_k‖². -/
def siteIn (m : Fin M → ℕ) (S : Finset (Fin K)) (W : Idx M N → ℝ) : ℝ :=
  ∑ k ∈ S, ∑ i, topV (m (mat k)) (xin X (gvarsT mat tr X N K W) k) i ^ 2

/-- R = Σ_{k∈S} m_k / d. -/
def siteRho (m : Fin M → ℕ) (d : ℕ) (S : Finset (Fin K)) : ℝ := ∑ k ∈ S, (m (mat k) : ℝ) / d

/-- **P51 §4.5 on the executed program.** Certified sources w ∈ Wc as in `transpose_sandwich_program` (m_w × d_w
    blocks, inputs supported, at most `cap` uses each way). Sites v: sets of transposed uses of distinct certified
    sources with common d_v > 0, globally ordered, at most J of them, at most capS forward and capS transposed uses of
    their sources in all. If u ≥ cap, capS, (|Wc| 4 9^cap + V 4 9^capS) e^{-u} ≤ δ and
    u / d_v ≤ ε² / (1024 J² (1 + R_v)) at every site, then with probability ≥ 1 − δ, at every site at once,
    (1 − ε) D ≤ ‖g‖² ≤ (1 + R + ε) D, and for every vector y that every consumer reads forward,
    ⟨y, g⟩² ≤ (1 − (1 − ε)/(1 + R)) ‖y‖² ‖g‖². -/
theorem transpose_sum_program (hX : Meas X) (Wc : Finset (Fin M)) (m d : Fin M → ℕ)
    (hd : ∀ w ∈ Wc, m w ≤ N ∧ d w ≤ N)
    (hpF : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d w ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
      ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    (cap : ℕ) (hcap : ∀ w ∈ Wc, (uses mat tr w false K).card ≤ cap ∧ (uses mat tr w true K).card ≤ cap)
    {V : ℕ} (site : Fin V → Finset (Fin K)) (dv : Fin V → ℕ) (hdv : ∀ v, 0 < dv v)
    (hsW : ∀ v, ∀ k ∈ site v, mat k ∈ Wc ∧ tr k = true ∧ d (mat k) = dv v)
    (hdist : ∀ v, Set.InjOn (fun k : Fin K => mat k) (site v : Set (Fin K)))
    (hG : ∀ v, GOrdered mat tr (consumers mat (site v)) K)
    (capS J : ℕ) (hcapS : ∀ v, (usesC mat tr (consumers mat (site v)) false K).card ≤ capS ∧
      (usesC mat tr (consumers mat (site v)) true K).card ≤ capS)
    (hJ : ∀ v, (site v).card ≤ J) (hJ1 : 1 ≤ J)
    {u ε δ : ℝ} (hu : (cap : ℝ) ≤ u) (huS : (capS : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hδ : ((Wc.card : ℝ) * (4 * 9 ^ cap) + V * (4 * 9 ^ capS)) * Real.exp (-u) ≤ δ)
    (hsite : ∀ v, u / dv v ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + siteRho mat m (dv v) (site v)))) :
    matsLaw M N {W | ∃ v, ¬ (
      (1 - ε) * siteIn mat tr X m (site v) W ≤ ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2 ∧
      ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2
        ≤ (1 + siteRho mat m (dv v) (site v) + ε) * siteIn mat tr X m (site v) W ∧
      ∀ a : ℕ, (∀ G : Fin N → Fin K → ℝ, ∀ k ∈ site v, ∃ f < K, mat f = mat k ∧ tr f = false ∧
          xin X G f = xin X G a) →
        (∑ j, topV (dv v) (xin X (gvarsT mat tr X N K W) a) j * siteGrad mat tr X m (dv v) (site v) W j) ^ 2
          ≤ (1 - (1 - ε) / (1 + siteRho mat m (dv v) (site v)))
            * (∑ j, topV (dv v) (xin X (gvarsT mat tr X N K W) a) j ^ 2)
            * ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2)}
      ≤ ENNReal.ofReal δ := by
  sorry

end TensorEngine.TransposeBounds
