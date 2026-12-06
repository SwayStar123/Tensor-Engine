/- Update maps: one optimizer step as a causal function of a weight's current value and its coherent gradient
   history (the gradient rescaled to Θ(1) per entry for a gradient aligned with the weight's inputs), entry by entry
   on vector-like weights (`EntMap`) and per n × n matrix (`MatMap`). A recursive state (momentum, Adam's moments) is a
   function of the history. The regularity each limit theorem reads of a map:
   * R (`EntMap.Regular`, `MatMap.Regular`): weighted C^{1,1} entry maps, span-form matrix maps with locally C^{1,1}
     coefficients in the factors' Gram moments (the top-k fluctuation CLT);
   * `MatMap.SpanForm` alone, with coefficients continuous at the limit moments (the frozen-program LLN);
   * `MatMap.EntryForm` with a bounded Lipschitz history map (the outer-function LLN of the Adam programs). -/
import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Ops.Updates
import TensorEngine.OpsReal

noncomputable section

namespace TensorEngine.Programs

/-- A causal update cannot distinguish gradient oracles that agree at every state. -/
theorem causal_run_eq {S G : Type*} (step : ℕ → S → G → S) {g g' : S → G} {r r' : ℕ → S}
    (hg : ∀ x, g x = g' x) (h0 : r 0 = r' 0)
    (hr : ∀ t, r (t + 1) = step t (r t) (g (r t)))
    (hr' : ∀ t, r' (t + 1) = step t (r' t) (g' (r' t))) (t : ℕ) : r t = r' t := by
  induction t with
  | zero => exact h0
  | succ t ih => rw [hr, hr', ih, hg]

/-- An entry update: the entry after step `t` from its current value and its coherent gradient history `g 0..g t`. -/
abbrev EntMap := (t : ℕ) → ℝ → (Fin (t + 1) → ℝ) → ℝ

/-- An n × n matrix update at width `n`: the matrix after step `t` from the current one and its coherent gradient
    history. -/
abbrev MatMap := (n t : ℕ) → (Fin n → Fin n → ℝ) → (Fin (t + 1) → Fin n → Fin n → ℝ) → Fin n → Fin n → ℝ

/-- `F` is differentiable with a polynomially weighted Lipschitz derivative (a weighted C^{1,1} bound). -/
def C11Wn {k : ℕ} (F : (Fin k → ℝ) → ℝ) : Prop :=
  Differentiable ℝ F ∧
    ∃ L : ℝ, ∃ p : ℕ, ∀ x y, ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ L * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖

/-- Differentiable with a locally Lipschitz derivative. -/
def LocC11 {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (f : E → ℝ) : Prop :=
  Differentiable ℝ f ∧ ∀ s, ∃ δ > 0, ∃ L : ℝ, ∀ x ∈ Metric.ball s δ, ∀ y ∈ Metric.ball s δ,
    ‖fderiv ℝ f x - fderiv ℝ f y‖ ≤ L * ‖x - y‖

/-- The factors of a gradient history up to step `t`: (step, token). -/
abbrev Factor (t B : ℕ) := Fin (t + 1) × Fin B

/-- The Gram moments of left and right factors (`inl`, `inr`). -/
abbrev FactorGram (t B : ℕ) := Factor t B ⊕ Factor t B → Factor t B ⊕ Factor t B → ℝ

/-- The empirical Gram moments `(1/n) Σ_i f_i f'_i` of left factors `d` (`inl`) and right factors `h` (`inr`). -/
def factorGram {t B n : ℕ} (d h : Factor t B → Fin n → ℝ) : FactorGram t B :=
  fun a b => (∑ i, Sum.elim d h a i * Sum.elim d h b i) / n

/-- The history of `B` outer products `d (s, b) h (s, b)ᵀ` per step. -/
def outerHist {t B n : ℕ} (d h : Factor t B → Fin n → ℝ) : Fin (t + 1) → Fin n → Fin n → ℝ :=
  fun s i j => ∑ b, d (s, b) i * h (s, b) j

/-- R on an entry map: weighted C^{1,1} jointly in the current entry and the history, width-free. -/
def EntMap.Regular (f : EntMap) : Prop :=
  ∀ t, C11Wn fun x : Fin (t + 2) → ℝ => f t (x 0) fun s => x s.succ

/-- A span form of `F` at step `t` on histories of `B` outer products per step: the new matrix is `c` times the
    current one plus `1/√n` times a combination of the factors' outer products whose coefficients are functions of
    the factors' Gram moments (linear filters, decoupled decay, matrix polynomials of the history). -/
structure MatMap.SpanForm (F : MatMap) (B t : ℕ) where
  c : ℝ
  K : Factor t B → Factor t B → FactorGram t B → ℝ
  eq : ∀ n (W : Fin n → Fin n → ℝ) (d h : Factor t B → Fin n → ℝ),
    F n t W (outerHist d h) =
      fun i j => c * W i j + (∑ p, ∑ q, K p q (factorGram d h) * d p i * h q j) / Real.sqrt n

/-- R on a matrix map: at every step a span form with locally C^{1,1} coefficients. An entrywise nonlinear map of
    an n × n gradient (Adam's, a sign) has none. -/
def MatMap.Regular (F : MatMap) (B : ℕ) : Prop :=
  ∀ t, ∃ s : F.SpanForm B t, ∀ p q, LocC11 (s.K p q)

/-- An entry form of `F`: entry (i, j) is `c` times itself plus `1/√n` times a width-free map of its own coherent
    gradient history (entrywise Adam, sign, Lion). -/
structure MatMap.EntryForm (F : MatMap) where
  c : ℝ
  U : (t : ℕ) → (Fin (t + 1) → ℝ) → ℝ
  eq : ∀ n t (W : Fin n → Fin n → ℝ) G, F n t W G = fun i j => c * W i j + U t (fun s => G s i j) / Real.sqrt n

/-- An entry update with a history-dependent increment. -/
structure EntMap.EntryForm (f : EntMap) where
  c : ℝ
  U : (t : ℕ) → (Fin (t + 1) → ℝ) → ℝ
  eq : ∀ t w g, f t w g = c * w + U t g

/-- A history map that is bounded and Lipschitz at every history length (Adam's with ε > 0, 0 < β₂ < 1). -/
def BddLip (U : (t : ℕ) → (Fin (t + 1) → ℝ) → ℝ) : Prop :=
  ∀ t, ∃ C L : ℝ, (∀ g, |U t g| ≤ C) ∧ ∀ g g', |U t g - U t g'| ≤ L * ‖g - g'‖

/-! ### Standard maps at the μP rates: an entry moves by `η` times its update, an n × n matrix by `η / √n` times it -/

/-- Heavy-ball momentum (torch's SGD, dampening 0) with decoupled weight decay `wd`, on one entry. -/
def heavyBallEnt (η β wd : ℝ) : EntMap :=
  fun t w g => (1 - η * wd) * w - η * ∑ s : Fin (t + 1), β ^ (t - (s : ℕ)) * g s

/-- Heavy-ball momentum with decoupled weight decay on an n × n matrix. -/
def heavyBallMat (η β wd : ℝ) : MatMap :=
  fun n t W G i j => (1 - η * wd) * W i j - η / Real.sqrt n * ∑ s : Fin (t + 1), β ^ (t - (s : ℕ)) * G s i j

/-- SGD on one entry. -/
def sgdEnt (η : ℝ) : EntMap := fun t w g => w - η * g (Fin.last t)

/-- SGD on an n × n matrix. -/
def sgdMat (η : ℝ) : MatMap := fun n t W G i j => W i j - η / Real.sqrt n * G (Fin.last t) i j

/-- Adam's bias-corrected update of a history (`Ops.adamUpdate` at step `t + 1`). -/
def adamHist (β1 β2 ε : ℝ) (t : ℕ) (g : Fin (t + 1) → ℝ) : ℝ :=
  Ops.adamUpdate β1 β2 ε (fun j => if h : 0 < j ∧ j ≤ t + 1 then g ⟨j - 1, by omega⟩ else 0) (t + 1)

/-- Bias-corrected Adam on one entry. -/
def adamEnt (η β1 β2 ε : ℝ) : EntMap := fun t w g => w - η * adamHist β1 β2 ε t g

/-- Adam on a vector entry is in entry form. -/
def adamEnt_entryForm (η β1 β2 ε : ℝ) : (adamEnt η β1 β2 ε).EntryForm where
  c := 1
  U t g := -η * adamHist β1 β2 ε t g
  eq t w g := by
    simp only [adamEnt]
    ring

/-- Bias-corrected entrywise Adam on an n × n matrix. -/
def adamMat (η β1 β2 ε : ℝ) : MatMap :=
  fun n t W G i j => W i j - η / Real.sqrt n * adamHist β1 β2 ε t fun s => G s i j

/-- Entrywise Adam is in entry form. -/
def adamMat_entryForm (η β1 β2 ε : ℝ) : (adamMat η β1 β2 ε).EntryForm where
  c := 1
  U t g := -η * adamHist β1 β2 ε t g
  eq n t W G := by
    funext i j
    simp only [adamMat]
    ring

end TensorEngine.Programs
