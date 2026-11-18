/- NE⊗OR⊤ programs (Tensor Programs IVb, Thm 2.6.10 [TP4b:1219-1239]) in G-var form: the language.

   Line b holds a register h^b and a G-var g^b = W_(mat b) (σ_b h^b) / √n (Wᵀ when `tr b`). The register is an outer
   nonlinearity of order r_b of the rows R_α = (g_α^(<b), h_α^(<b)) ∈ ℝ^(b + b):
     h^b_α = n^(-r_b) Σ_(β ∈ [n]^(r_b)) ψ_b(R_α; R_β₁, …, R_β_(r_b))   (diagonals included).
   Nonlin is order 0; Avg (a scalar) is an order-1 register that ignores R_α, a constant vector read at every row, so
   scalars need no separate type; initial Gaussian vectors are G-vars of a fresh matrix on a constant register. The
   input map `xO` is a `GenX.InMap`: an executed NE⊗OR⊤ program is the general NETSOR⊤ program
   `GenX.gvarsT mat tr (xO σ r ψ)`, so exact resampling (`resampleGen_law`) applies with no rank hypothesis. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.Base

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Outer

/-- Outer kernels: line b of order r b reads the outer row and r b summed rows, each in ℝ^(b + b). -/
abbrev Kern (r : ℕ → ℕ) : Type := (b : ℕ) → (Fin (b + b) → ℝ) → (Fin (r b) → Fin (b + b) → ℝ) → ℝ

variable (r : ℕ → ℕ) (ψ : Kern r) {n : ℕ}

/-- The registers of a stage-a G-var array: h^b for b ≤ a (0 beyond). -/
def reg {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) : Fin n → ℝ :=
  if h : b ≤ a then
    let R : Fin n → Fin (b + b) → ℝ := fun γ =>
      Fin.append (fun c : Fin b => G γ (Fin.castLE h c)) (fun c : Fin b => reg G c γ)
    fun α => (∑ β : Fin (r b) → Fin n, ψ b (R α) (fun l => R (β l))) / (n : ℝ) ^ r b
  else 0
termination_by b
decreasing_by exact c.isLt

/-- The row R_γ = (g_γ^(<b), h_γ^(<b)) of a stage-a array, b ≤ a. -/
def row {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) (h : b ≤ a) (γ : Fin n) : Fin (b + b) → ℝ :=
  Fin.append (fun c : Fin b => G γ (Fin.castLE h c)) (fun c : Fin b => reg r ψ G c γ)

lemma reg_eq {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) :
    reg r ψ G b = if h : b ≤ a then fun α =>
      (∑ β : Fin (r b) → Fin n, ψ b (row r ψ G b h α) (fun l => row r ψ G b h (β l))) / (n : ℝ) ^ r b
    else 0 := by
  rw [reg]
  rfl

lemma reg_of_le {a : ℕ} (G : Fin n → Fin a → ℝ) {b : ℕ} (h : b ≤ a) (α : Fin n) :
    reg r ψ G b α
      = (∑ β : Fin (r b) → Fin n, ψ b (row r ψ G b h α) (fun l => row r ψ G b h (β l))) / (n : ℝ) ^ r b := by
  rw [reg_eq, dif_pos h]

/-- The input map of an NE⊗OR⊤ program: x̃^a = σ_a h^a. -/
def xO (σ : ℕ → ℝ) : GenX.InMap := fun a G j => σ a * reg r ψ G a j

/-- Every kernel is measurable. -/
def KernMeas : Prop :=
  ∀ b, Measurable fun p : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) => ψ b p.1 p.2

variable {r ψ}

/-- Registers are measurable functions of the G-var array. -/
lemma measurable_reg (hψ : KernMeas r ψ) {a : ℕ} :
    ∀ b, Measurable fun G : Fin n → Fin a → ℝ => reg r ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  by_cases h : b ≤ a
  · have hrow : ∀ γ, Measurable fun G : Fin n → Fin a → ℝ => row r ψ G b h γ := fun γ => by
      refine measurable_pi_iff.2 fun i => Fin.addCases (fun c => ?_) (fun c => ?_) i
      · simp only [row, Fin.append_left]
        exact (measurable_pi_apply _).comp (measurable_pi_apply γ)
      · simp only [row, Fin.append_right]
        exact (measurable_pi_apply γ).comp (ih c c.isLt)
    have e : (fun G : Fin n → Fin a → ℝ => reg r ψ G b) = fun G α =>
        (∑ β : Fin (r b) → Fin n, ψ b (row r ψ G b h α) (fun l => row r ψ G b h (β l))) / (n : ℝ) ^ r b :=
      funext fun G => funext fun α => reg_of_le r ψ G h α
    rw [e]
    refine measurable_pi_iff.2 fun α => (Finset.measurable_sum _ fun β _ => ?_).div_const _
    exact (hψ b).comp ((hrow α).prodMk (measurable_pi_iff.2 fun l => hrow (β l)))
  · have e : (fun G : Fin n → Fin a → ℝ => reg r ψ G b) = fun _ => 0 :=
      funext fun G => by rw [reg_eq, dif_neg h]
    rw [e]
    exact measurable_const

lemma meas_xO (σ : ℕ → ℝ) (hψ : KernMeas r ψ) : GenX.Meas (xO r ψ σ) := fun _ a =>
  measurable_pi_iff.2 fun j => measurable_const.mul ((measurable_pi_apply j).comp (measurable_reg hψ a))

/-- Registers do not change when later G-vars are appended. -/
lemma reg_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) :
    ∀ b ≤ k, reg r ψ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) b = reg r ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  have hrow : ∀ γ, row r ψ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) b (hb.trans (Nat.le_succ k)) γ
      = row r ψ G b hb γ := fun γ => by
    unfold row
    congr 1
    · funext c
      have : (Fin.castLE (hb.trans (Nat.le_succ k)) c : Fin (k + 1)) = Fin.castSucc (Fin.castLE hb c) := rfl
      rw [this]
      exact Fin.snoc_castSucc (α := fun _ => ℝ) _ _ _
    · funext c
      rw [ih c c.isLt (c.isLt.le.trans hb)]
  funext α
  rw [reg_of_le r ψ _ (hb.trans (Nat.le_succ k)), reg_of_le r ψ G hb]
  simp only [hrow]

/-- Registers of a restricted array are those of the full array. -/
lemma reg_restrict {k a : ℕ} (G : Fin n → Fin k → ℝ) (ha : a ≤ k) :
    ∀ b ≤ a, reg r ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) b = reg r ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  have hrow : ∀ γ, row r ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) b hb γ = row r ψ G b (hb.trans ha) γ :=
    fun γ => by
      unfold row
      congr 1
      funext c
      rw [ih c c.isLt (c.isLt.le.trans hb)]
  funext α
  rw [reg_of_le r ψ _ hb, reg_of_le r ψ G (hb.trans ha)]
  simp only [hrow]

lemma xin_xO (σ : ℕ → ℝ) {k : ℕ} (G : Fin n → Fin k → ℝ) {a : ℕ} (ha : a ≤ k) :
    GenX.xin (xO r ψ σ) G a = fun j => σ a * reg r ψ G a j := by
  funext j
  unfold GenX.xin
  rw [dif_pos ha]
  show σ a * reg r ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) a j = _
  rw [reg_restrict G ha a le_rfl]

end TensorEngine.Programs.Outer
