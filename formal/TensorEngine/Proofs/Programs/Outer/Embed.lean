/- NETSOR⊤⁺ is the special case of NE⊗OR⊤ whose outer nonlinearities have order 1 and ignore the outer row (P73 §7).

   A NETSOR⊤⁺ program (`GenX.xM σ φ ψ`, K G-vars) runs as the NE⊗OR⊤ program with 2K lines: line 2b is the moment
   m_b = n⁻¹ Σ_β ψ_b(m_(<b); g_β^(<b)) (an order-1 register read at every row; its G-var has σ = 0, so it is 0), line
   2b + 1 the input σ_b φ_b(m_(<b); g_α^(<b)) (order 0) of G-var b, on the same matrix and orientation. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MMom
import TensorEngine.Proofs.Programs.Outer.Lang
import TensorEngine.Proofs.Programs.Stability.Perturb

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Outer

/-- Coordinate i of a vector (0 out of range). -/
def rd {m : ℕ} (u : Fin m → ℝ) (i : ℕ) : ℝ := if h : i < m then u ⟨i, h⟩ else 0

lemma rd_of_lt {m : ℕ} (u : Fin m → ℝ) {i : ℕ} (h : i < m) : rd u i = u ⟨i, h⟩ := dif_pos h

lemma rd_append_left {m m' : ℕ} (x : Fin m → ℝ) (y : Fin m' → ℝ) {i : ℕ} (h : i < m) :
    rd (Fin.append x y) i = x ⟨i, h⟩ := by
  rw [rd_of_lt _ (h.trans_le (Nat.le_add_right m m'))]
  exact Fin.append_left x y ⟨i, h⟩

lemma rd_append_right {m m' : ℕ} (x : Fin m → ℝ) (y : Fin m' → ℝ) {i : ℕ} (h : i < m') :
    rd (Fin.append x y) (m + i) = y ⟨i, h⟩ := by
  rw [rd_of_lt _ (Nat.add_lt_add_left h m)]
  exact Fin.append_right x y ⟨i, h⟩

/-- Orders of the embedded program: moments (even lines) 1, inputs (odd lines) 0. -/
def ordM (b : ℕ) : ℕ := if b % 2 = 0 then 1 else 0

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Kernels of the embedded program; the moment m_c sits in register 2c, the G-var g^c in G-var 2c + 1. -/
def kernM : Kern ordM := fun b u v =>
  if h : 0 < ordM b then
    ψ (b / 2) (fun c : Fin (b / 2) => rd u (b + 2 * c)) (fun c : Fin (b / 2) => rd (v ⟨0, h⟩) (2 * c + 1))
  else φ (b / 2) (fun c : Fin (b / 2) => rd u (b + 2 * c)) (fun c : Fin (b / 2) => rd u (2 * c + 1))

/-- Matrices, orientations and scales of the embedded program. -/
def matM (b : ℕ) : Fin M := mat (b / 2)

def trM (b : ℕ) : Bool := tr (b / 2)

def sigM (b : ℕ) : ℝ := if b % 2 = 0 then 0 else σ (b / 2)

variable {n : ℕ}

lemma sum_fin_one {m : ℕ} (hm : m = 1) (F : Fin n → ℝ) :
    ∑ β : Fin m → Fin n, F (β ⟨0, by omega⟩) = ∑ i, F i := by
  subst hm
  exact Fintype.sum_equiv (Equiv.funUnique (Fin 1) (Fin n)) _ _ fun β => rfl

/-- The registers of an embedded array interleaving the G-vars of G (odd lines) are the moments and inputs of G. -/
lemma reg_embed {a k : ℕ} (G' : Fin n → Fin a → ℝ) (G : Fin n → Fin k → ℝ) (ha : a ≤ 2 * k + 1)
    (hI : ∀ γ (c : ℕ) (hc : 2 * c + 1 < a), G' γ ⟨2 * c + 1, hc⟩ = rd (G γ) c) :
    ∀ b ≤ a, ∀ γ, reg ordM (kernM φ ψ) G' b γ = if b % 2 = 0 then GenX.momF ψ G (b / 2)
      else φ (b / 2) (fun c : Fin (b / 2) => GenX.momF ψ G c) (fun c : Fin (b / 2) => rd (G γ) c) := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb γ
  have hmom : ∀ δ, (fun c : Fin (b / 2) => rd (row ordM (kernM φ ψ) G' b hb δ) (b + 2 * c))
      = fun c : Fin (b / 2) => GenX.momF ψ G c := fun δ => funext fun c => by
    have hc : 2 * (c : ℕ) < b := by omega
    rw [row, rd_append_right _ _ hc, ih _ hc (hc.le.trans hb) δ, if_pos (by omega)]
    congr 1
    omega
  have hg : ∀ δ, (fun c : Fin (b / 2) => rd (row ordM (kernM φ ψ) G' b hb δ) (2 * c + 1))
      = fun c : Fin (b / 2) => rd (G δ) c := fun δ => funext fun c => by
    have hc : 2 * (c : ℕ) + 1 < b := by omega
    rw [row, rd_append_left _ _ hc]
    exact hI δ c (hc.trans_le hb)
  rw [reg_of_le _ _ G' hb]
  by_cases he : b % 2 = 0
  · have ho : ordM b = 1 := if_pos he
    have hk : b / 2 ≤ k := by omega
    rw [if_pos he, GenX.momF_eq, dif_pos hk]
    have hsum : ∀ β : Fin (ordM b) → Fin n, kernM φ ψ b (row ordM (kernM φ ψ) G' b hb γ)
        (fun l => row ordM (kernM φ ψ) G' b hb (β l))
        = ψ (b / 2) (fun c : Fin (b / 2) => GenX.momF ψ G c) (fun c => rd (G (β ⟨0, by omega⟩)) c) := fun β => by
      rw [kernM, dif_pos (by omega), hmom, hg]
    simp only [hsum]
    rw [sum_fin_one ho (fun i => ψ (b / 2) (fun c : Fin (b / 2) => GenX.momF ψ G c) (fun c => rd (G i) c)),
      ho, pow_one]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    congr 1
    funext c
    exact rd_of_lt _ (c.isLt.trans_le hk)
  · have ho : ordM b = 0 := if_neg he
    rw [if_neg he]
    have hsum : ∀ β : Fin (ordM b) → Fin n, kernM φ ψ b (row ordM (kernM φ ψ) G' b hb γ)
        (fun l => row ordM (kernM φ ψ) G' b hb (β l))
        = φ (b / 2) (fun c : Fin (b / 2) => GenX.momF ψ G c) (fun c => rd (G γ) c) := fun β => by
      rw [kernM, dif_neg (by omega), hmom, hg]
    simp only [hsum, ho, pow_zero, div_one, sum_const, card_univ, Fintype.card_unique, one_smul]

/-- The G-vars of the embedded program: line 2c is 0 (σ = 0). -/
lemma gvarsT_embed_even (Ws : Idx M n → ℝ) {c K' : ℕ} (h : 2 * c < K') (γ : Fin n) :
    GenX.gvarsT (matM mat) (trM tr) (xO ordM (kernM φ ψ) (sigM σ)) n K' Ws γ ⟨2 * c, h⟩ = 0 := by
  rw [Stab.gvars_col _ _ _ Ws h γ, xin_xO _ _ le_rfl]
  have h0 : sigM σ (2 * c) = 0 := if_pos (by omega)
  simp only [h0, zero_mul]
  split_ifs <;> simp

/-- **NETSOR⊤⁺ inside NE⊗OR⊤.** G-var 2c + 1 of the embedded program is G-var c of the NETSOR⊤⁺ program, at every
    width and for every draw of the matrices. -/
theorem gvarsT_embed (Ws : Idx M n → ℝ) : ∀ c {K' K'' : ℕ} (h' : 2 * c + 1 < K') (h'' : c < K'') (γ : Fin n),
    GenX.gvarsT (matM mat) (trM tr) (xO ordM (kernM φ ψ) (sigM σ)) n K' Ws γ ⟨2 * c + 1, h'⟩
      = GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K'' Ws γ ⟨c, h''⟩ := by
  intro c
  induction c using Nat.strong_induction_on with
  | _ c ih =>
  intro K' K'' h' h'' γ
  rw [Stab.gvars_col _ _ _ Ws h' γ, Stab.gvars_col _ _ _ Ws h'' γ]
  have hmat : matM mat (2 * c + 1) = mat c := congrArg mat (by omega)
  have htr : trM tr (2 * c + 1) = tr c := congrArg tr (by omega)
  have hin : GenX.xin (xO ordM (kernM φ ψ) (sigM σ))
      (GenX.gvarsT (matM mat) (trM tr) (xO ordM (kernM φ ψ) (sigM σ)) n (2 * c + 1) Ws) (2 * c + 1)
      = GenX.xin (GenX.xM σ φ ψ) (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n c Ws) c := by
    rw [xin_xO _ _ le_rfl]
    funext j
    rw [GenX.xin_xM σ φ ψ _ le_rfl j, reg_embed φ ψ _ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n c Ws) le_rfl
      (fun δ c' hc => ?_) _ le_rfl j, if_neg (by omega), sigM, if_neg (by omega)]
    · have h2 : (2 * c + 1) / 2 = c := by omega
      rw [h2]
      congr 2
      funext c'
      exact rd_of_lt _ c'.isLt
    · rw [ih c' (by omega) (K'' := c) hc (by omega) δ, rd_of_lt]
  rw [hmat, htr, hin]

/-- The registers of the embedded program at the even lines are the NETSOR⊤⁺ moments. -/
theorem reg_embed_mom (Ws : Idx M n → ℝ) {K b : ℕ} (hb : b ≤ K) (γ : Fin n) :
    reg ordM (kernM φ ψ) (GenX.gvarsT (matM mat) (trM tr) (xO ordM (kernM φ ψ) (sigM σ)) n (2 * K) Ws) (2 * b) γ
      = GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b := by
  rw [reg_embed φ ψ _ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) (by omega) (fun δ c hc => ?_) _ (by omega) γ,
    if_pos (by omega)]
  · congr 1
    omega
  · rw [gvarsT_embed mat tr σ φ ψ Ws c (K'' := K) hc (by omega) δ, rd_of_lt]

end TensorEngine.Programs.Outer
