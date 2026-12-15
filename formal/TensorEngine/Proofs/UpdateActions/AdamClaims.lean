/- The part of `Proofs/UpdateActions/Adam.lean` with the results that use proven claims. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Calculus
import TensorEngine.Proofs.UpdateActions.Adam

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **Adam's executed step entry is at most `adamBound`, at every step count and for every gradient sequence**
    (claims.ADAM_STEP_BOUND: the t = n + 1 bound and its uniform-in-t form for β₁² < β₂; ε ≥ 0). -/
theorem abs_adamDir_le {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε)
    (g : ℕ → ℝ) (t : ℕ) : |adamDir b1 b2 ε g t| ≤ adamBound b1 b2 := by
  have hb2p : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  have hb1l : b1 < 1 := by nlinarith
  obtain ⟨h1, h2, -, -⟩ := adam_step_bound_identity_holds
  cases t with
  | zero => simp [adamDir, mom1, adamBound_nonneg hb1 hb hb2]
  | succ n =>
    have hs := h1 b1 b2 ε hb1 hb1l hb2p.le hb2 (Or.inl hb2p) hε g (mom1 b1 g) (mom2 b2 g) rfl rfl (fun t => rfl) (fun t => rfl) n
    have hden : 0 ≤ Real.sqrt (mom2 b2 g (n + 1) / (1 - b2 ^ (n + 1))) + ε := add_nonneg (Real.sqrt_nonneg _) hε
    have he : |adamDir b1 b2 ε g (n + 1)|
        = |mom1 b1 g (n + 1) / (1 - b1 ^ (n + 1))| / (Real.sqrt (mom2 b2 g (n + 1) / (1 - b2 ^ (n + 1))) + ε) := by
      unfold adamDir
      rw [abs_div, abs_of_nonneg hden]
    rw [he]
    exact hs.trans (h2 b1 b2 hb1 hb2p hb2 hb n)

/-- **Adam's step and grown part act at most with the aligned gain, for every input and change.** The step at count
    t ≥ 1 is ΔW = −η_t · adamDir (per entry, on that entry's gradient sequence, any sequence), the grown part is
    the sum of the earlier steps G = −Σ_{1 ≤ s < t} η_s adamDir_s, |η_s| ≤ ηm. Hypotheses: 0 ≤ β₁, β₁² < β₂ < 1,
    ε ≥ 0; the layer's tensors as in `LinLayer.Claims` (L² entries of the input and changes, init rows independent of
    the changes, only for the init part's integrability) and measurable entries of ΔW and G; the model's scales:
    ηm² ~ μ and ~ gr (the learning rate times the O(1) entry bound), n² ~ the update gains `gs` (for the engine's
    "aligned" gains: `upperSum_sq_aligned`; for its "sign" gains only with bounded positions:
    `upperSum_sq_sign`). Conclusion: the `actions` field with Gq = n², qmu = (ηm adamBound)², Ka = 1. -/
theorem actions_of_adam {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε)
    (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ)
    (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * adamDir b1 b2 ε (g N ω i j) t)
    (hG : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * adamDir b1 b2 ε (g N ω i j) s)
    (hmu : Upper A r (fun N => ηm N ^ 2) μ) (hgr : Upper A r (fun N => ηm N ^ 2) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) :
    ActionsField L A r X DX μ gr gs :=
  actions_of_directions L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm
    (fun N ω i j s => adamDir b1 b2 ε (g N ω i j) s) (adamBound b1 b2)
    (fun N ω i j s => abs_adamDir_le hb1 hb hb2 hε _ s) t η ηm hη hΔ hG ht hmu hgr hgs

end TensorEngine.Rules.Actions
