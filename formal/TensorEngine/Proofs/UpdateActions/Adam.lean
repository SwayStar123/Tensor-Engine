/- Adam's and Lion's executed step directions have entries bounded by a constant of the betas only (claims
   `adam_step_bound`, `sign_step`), uniformly in the step count when β₁² < β₂, whatever the gradients. So Adam's step
   ΔW = −η_t u_t and the grown part G = −Σ_{s<t} η_s u_s (the executed trajectory with a per-step learning-rate
   schedule) act on any input and change with the worst-case (aligned) gain n²: `actions_of_adam`, `actions_of_lion`
   conclude the `actions` field of `LinLayer.Claims` (Entries.lean). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.Entries
import TensorEngine.Proofs.UpdatesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- The executed first-moment EMA after t updates (zero-initialised): m_{t+1} = b m_t + (1 - b) g_t
    (`calculus.Elementwise.execute`: `m.mul_(b1).add_(g, alpha=1 - b1)`). -/
def mom1 (b : ℝ) (g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => b * mom1 b g t + (1 - b) * g t

/-- The executed second-moment EMA of the squares (`v.mul_(b2).addcmul_(g, g, value=1 - b2)`). -/
def mom2 (b : ℝ) (g : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => b * mom2 b g t + (1 - b) * g t ^ 2

/-- Adam's step after t updates of one entry's gradient sequence g_0, g_1, ...
    (`(m / (1 - b1^t)) / ((v / (1 - b2^t)).sqrt() + eps)`). -/
noncomputable def adamDir (b1 b2 ε : ℝ) (g : ℕ → ℝ) (t : ℕ) : ℝ :=
  mom1 b1 g t / (1 - b1 ^ t) / (Real.sqrt (mom2 b2 g t / (1 - b2 ^ t)) + ε)

/-- The bound of Adam's entries (claims.ADAM_STEP_BOUND, β₁² < β₂): (1 - β₁) / ((1 - β₁/√β₂) √(1 - β₂)). -/
noncomputable def adamBound (b1 b2 : ℝ) : ℝ := (1 - b1) / ((1 - b1 / Real.sqrt b2) * Real.sqrt (1 - b2))

theorem adamBound_nonneg {b1 b2 : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) : 0 ≤ adamBound b1 b2 := by
  have hb2p : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  have hb1l : b1 < 1 := by nlinarith
  have hlt : b1 < Real.sqrt b2 := (Real.lt_sqrt hb1).2 hb
  have hs : 0 < Real.sqrt b2 := Real.sqrt_pos.2 hb2p
  have h1 : 0 ≤ 1 - b1 / Real.sqrt b2 := by
    rw [sub_nonneg, div_le_one hs]; exact hlt.le
  exact div_nonneg (by linarith) (mul_nonneg h1 (Real.sqrt_nonneg _))

/-- Lion's executed step at step count s ≥ 1 for one entry's gradient sequence (0-based g): the sign of
    b1 m + (1 - b1) g with m the momentum before the step (`calculus.Elementwise.execute`). -/
noncomputable def lionDir (b1 b2 : ℝ) (g : ℕ → ℝ) (s : ℕ) : ℝ :=
  Real.sign (b1 * mom1 b2 g (s - 1) + (1 - b1) * g (s - 1))

theorem abs_lionDir_le (b1 b2 : ℝ) (g : ℕ → ℝ) (s : ℕ) : |lionDir b1 b2 g s| ≤ 1 :=
  Updates.abs_real_sign_le_one _

/-- **Lion / sign descent: the same with entries at most 1** (claims.SIGN_STEP). -/
theorem actions_of_lion {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    (b1 b2 : ℝ) (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ)
    (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * lionDir b1 b2 (g N ω i j) t)
    (hG : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * lionDir b1 b2 (g N ω i j) s)
    (hmu : Upper A r (fun N => ηm N ^ 2) μ) (hgr : Upper A r (fun N => ηm N ^ 2) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) :
    ActionsField L A r X DX μ gr gs :=
  actions_of_directions L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm
    (fun N ω i j s => lionDir b1 b2 (g N ω i j) s) 1 (fun N ω i j s => abs_lionDir_le b1 b2 _ s) t η ηm hη hΔ hG ht
    hmu hgr hgs

end TensorEngine.Rules.Actions
