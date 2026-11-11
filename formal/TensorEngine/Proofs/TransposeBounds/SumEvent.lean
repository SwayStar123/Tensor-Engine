/- The deterministic step of P51 §4.5 on the resampled program: off the per-consumer forward and span events and the
   site's two events on the concatenated transposed table (against the complement of the consumers' joint forward
   span H, and against H), the sum z = √N Σ_{k∈S} g^k of a site's transposed uses of distinct, globally ordered
   matrices has (1 − ε) D ≤ ‖z‖² / d ≤ (1 + R + ε) D, D = Σ ‖x_k‖², and the radial bound against any vector all
   consumers read forward. -/
import TensorEngine.Proofs.TransposeBounds.Joint
import TensorEngine.Proofs.TransposeBounds.SumArith

open Finset
open TensorEngine.Programs (dot cls)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- D = Σ_{k∈S} ‖x_k‖², the site's input energy. -/
def siteD (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ) : ℝ := ∑ k ∈ S, ∑ i, xin X G k i ^ 2

/-- ‖crop_d z‖², z = √N Σ_{k∈S} g^k. -/
def siteZ (d : ℕ) (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ) : ℝ :=
  ∑ j : Fin N, if (j : ℕ) < d then (√N * ∑ k ∈ S, colOf G k j) ^ 2 else 0

/-- The site's bands on the G-vars G: (1 − ε) D ≤ ‖z‖²/d ≤ (1 + R + ε) D, and for every vector y = x_a that every
    consumer reads forward, ⟨y, crop_d z⟩² ≤ (1 − (1 − ε)/(1 + R)) ‖y‖² ‖crop_d z‖². -/
def SiteOK (ε R : ℝ) (d : ℕ) (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ) : Prop :=
  (1 - ε) * siteD X S G ≤ siteZ d S G / d ∧ siteZ d S G / d ≤ (1 + R + ε) * siteD X S G ∧
    ∀ a : ℕ, (∀ k ∈ S, ∃ f < K, mat f = mat k ∧ tr f = false ∧ xin X G f = xin X G a) →
      (∑ j : Fin N, if (j : ℕ) < d then xin X G a j * (√N * ∑ k ∈ S, colOf G k j) else 0) ^ 2
        ≤ (1 - (1 - ε) / (1 + R)) * (∑ j, xin X G a j ^ 2) * siteZ d S G

/-- **The deterministic site step.** Transposed uses S of distinct matrices (the consumers), globally ordered, inputs
    supported on the first m_w (transposed) and d (forward) coordinates, at most u forward uses per consumer and in
    all; off (per consumer) the forward Gram event and the event of its transposed table against its forward span,
    and (per site) the events of the consumers' concatenated transposed table against the complement P_H of their
    joint forward span H and against H, the site is in its bands at R = Σ_{k∈S} m_k / d. -/
theorem site_resampled {S : Finset (Fin K)} {d : ℕ} {m : Fin M → ℕ} (hd : 0 < d) (hdN : d ≤ N)
    (hSt : ∀ k ∈ S, tr k = true) (hinj : Set.InjOn (fun k : Fin K => mat k) (S : Set (Fin K)))
    (hG : GOrdered mat tr (consumers mat S) K)
    (hpF : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ k ∈ S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = mat k → tr t = true →
      ∀ i : Fin N, m (mat k) ≤ (i : ℕ) → xin X G t i = 0)
    {u ε : ℝ} {J : ℕ} (hcap : ∀ k ∈ S, ((uses mat tr (mat k) false K).card : ℝ) ≤ u)
    (hcapS : ((usesC mat tr (consumers mat S) false K).card : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hJ : S.card ≤ J) (hJ1 : 1 ≤ J)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + ∑ k ∈ S, (m (mat k) : ℝ) / d)))
    (E : Fin N → Fin K → ℝ)
    (h1 : ∀ k ∈ S, ¬ GramBad (4 * √(m (mat k) * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 (m (mat k)))
      (fun i l => E i (enum (uses mat tr (mat k) false K) l)))
    (hQ : ∀ k ∈ S, ¬ GramBad (4 * √(((uses mat tr (mat k) false K).card : ℝ) * u) + 4 * u)
      (projQ (uses mat tr (mat k) false K) fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (uses mat tr (mat k) true K) l)))
    (hH : ¬ GramBad (4 * √(d * u) + 4 * u)
      (projC (usesC mat tr (consumers mat S) false K)
        (fun t => qd (jcls mat tr (consumers mat S)) X (Fprog mat tr X K (ansS mat tr X K E)) t) d)
      (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l)))
    (hQH : ¬ GramBad (4 * √(((usesC mat tr (consumers mat S) false K).card : ℝ) * u) + 4 * u)
      (projQ (usesC mat tr (consumers mat S) false K)
        fun t => qd (jcls mat tr (consumers mat S)) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l))) :
    SiteOK mat tr X ε (∑ k ∈ S, (m (mat k) : ℝ) / d) d S (Fprog mat tr X K (ansS mat tr X K E)) := by
  sorry

end TensorEngine.TransposeBounds
