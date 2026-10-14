/- EXACT sublayer stacks. A sublayer is exact when its three channels sum to its trained output at x + s minus its base
   output at x; then the stack's base stream is the network's forward stream at the base parameters and the base stream
   plus the tracked change is the forward stream at the trained parameters (`sub_exact`), so the stack theorems bound
   the trained network's displacement from the base network. Sublayers whose four bounds hold for every stream and
   change (`SubBound`: no ball), alternated as [X_0, Y_0, X_1, Y_1, ...] (`alt`), give the depth recursion's bound with
   the summed constants (`pair_stream`). -/
import TensorEngine.Proofs.TrainedStack.SubStack

open Finset

namespace TensorEngine.Rules.TrainedDeep

variable {T n : ℕ}

/-! ### the forward stream and exactness -/

/-- The forward stream of residual sublayers with outputs b_l: x_(l+1) = x_l + k b_l(x_l). -/
noncomputable def stream (b : ℕ → (Fin T → Fin n → ℝ) → Fin T → Fin n → ℝ) (k : ℝ) (x0 : Fin T → Fin n → ℝ) :
    ℕ → Fin T → Fin n → ℝ
  | 0 => x0
  | l + 1 => fun i a => stream b k x0 l i a + k * b l (stream b k x0 l) i a

theorem subx_eq_stream (S : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (j : ℕ) :
    subx S k x0 s0 j = stream (fun l => (S l).b) k x0 j := by
  induction j with
  | zero => rfl
  | succ j ih => rw [subx_succ, ih]; rfl

/-- **Exactness**: if every sublayer's channels sum to b'_l(x + s) − b_l(x), the base stream plus the change is the forward
    stream of the b'_l from x0 + s0. -/
theorem sub_exact (S : ℕ → Sub T n) (b' : ℕ → (Fin T → Fin n → ℝ) → Fin T → Fin n → ℝ)
    (h : ∀ l X V i a, (S l).db X V 0 i a + (S l).db X V 1 i a + (S l).db X V 2 i a
      = b' l (fun j c => X j c + V j c) i a - (S l).b X i a) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (j : ℕ) :
    (fun i a => subx S k x0 s0 j i a + subs S k x0 s0 j i a) = stream b' k (fun i a => x0 i a + s0 i a) j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [subx_succ, subs_succ]
    funext i a
    show _ = stream b' k _ j i a + k * b' j (stream b' k _ j) i a
    rw [← ih]
    have hj := h j (subx S k x0 s0 j) (subs S k x0 s0 j) i a
    simp only at hj ⊢
    rw [hj]
    ring

/-! ### global bounds and alternation -/

/-- A sublayer's four bounds for EVERY stream X and change V. -/
def SubBound (S : Sub T n) (F U0 U1 Λ : ℝ) : Prop :=
  ∀ X V, mxs T n (S.b X) ≤ F ∧ mxs T n (S.db X V 0) ≤ U0 ∧ mxs T n (S.db X V 1) ≤ U1 ∧
    mxs T n (S.db X V 2) ≤ Λ * mxs T n V

theorem SubBound.ok {S : ℕ → Sub T n} {l : ℕ} {F U0 U1 Λ : ℝ} (h : SubBound (S l) F U0 U1 Λ) (k : ℝ)
    (x0 s0 : Fin T → Fin n → ℝ) : SubOK S k x0 s0 F U0 U1 Λ l :=
  h _ _

theorem SubBound.mono {S : Sub T n} {F U0 U1 Λ F' U0' U1' Λ' : ℝ} (h : SubBound S F U0 U1 Λ) (hF : F ≤ F')
    (h0 : U0 ≤ U0') (h1 : U1 ≤ U1') (hΛ : Λ ≤ Λ') : SubBound S F' U0' U1' Λ' := fun X V =>
  have h := h X V
  ⟨h.1.trans hF, h.2.1.trans h0, h.2.2.1.trans h1, h.2.2.2.trans (mul_le_mul_of_nonneg_right hΛ (mxs_nonneg _))⟩

/-- The sequence [X_0, Y_0, X_1, Y_1, ...]. -/
def alt (X Y : ℕ → Sub T n) : ℕ → Sub T n := fun l => if l % 2 = 0 then X (l / 2) else Y (l / 2)

theorem alt_even (X Y : ℕ → Sub T n) (j : ℕ) : alt X Y (2 * j) = X j := by
  have h1 : (2 * j) % 2 = 0 := by omega
  have h2 : (2 * j) / 2 = j := by omega
  simp only [alt, h1, h2, ↓reduceIte]

theorem alt_odd (X Y : ℕ → Sub T n) (j : ℕ) : alt X Y (2 * j + 1) = Y j := by
  have h1 : (2 * j + 1) % 2 ≠ 0 := by omega
  have h2 : (2 * j + 1) / 2 = j := by omega
  simp only [alt, h1, h2, ↓reduceIte]

/-- **The pair stack**: L pairs [X_l, Y_l] whose sublayers satisfy their four bounds globally with (Fa, U0a, U1a, Λa) and
    (Fb, U0b, U1b, Λb). If k² (2L)² (Λa + Λb) ≤ c1 and k² (2L)² (U0a + U0b + U1a + U1b) ≤ c2, the stream's change obeys
    mxs s_i ≤ (4 mxs s_0 + 4 c2) exp(4 c1) for every i ≤ 2L and the base stream mxs x_j ≤ 2 mxs x_0 + 2 k² (2L)² (Fa + Fb):
    uniform in the depth when k² L² = O(1) (alpha = 1), with no smallness condition. -/
theorem pair_stream (X Y : ℕ → Sub T n) (k : ℝ) (x0 s0 : Fin T → Fin n → ℝ) (L : ℕ) (hL : 0 < L)
    {Fa U0a U1a Λa Fb U0b U1b Λb c1 c2 : ℝ} (hX : ∀ l < L, SubBound (X l) Fa U0a U1a Λa)
    (hY : ∀ l < L, SubBound (Y l) Fb U0b U1b Λb) (hFa : 0 ≤ Fa) (hFb : 0 ≤ Fb) (h0a : 0 ≤ U0a) (h0b : 0 ≤ U0b)
    (h1a : 0 ≤ U1a) (h1b : 0 ≤ U1b) (hΛa : 0 ≤ Λa) (hΛb : 0 ≤ Λb)
    (hc1 : k ^ 2 * ((2 * L : ℕ) : ℝ) ^ 2 * (Λa + Λb) ≤ c1)
    (hc2 : k ^ 2 * ((2 * L : ℕ) : ℝ) ^ 2 * ((U0a + U0b) + (U1a + U1b)) ≤ c2) :
    (∀ i ≤ 2 * L, mxs T n (subs (alt X Y) k x0 s0 i) ≤ (4 * mxs T n s0 + 4 * c2) * Real.exp (4 * c1)) ∧
    ∀ j ≤ 2 * L, mxs T n (subx (alt X Y) k x0 s0 j) ≤ 2 * mxs T n x0 + 2 * (k ^ 2 * (((2 * L : ℕ) : ℝ) ^ 2 * (Fa + Fb))) := by
  have hok : ∀ l < 2 * L, SubOK (alt X Y) k x0 s0 (Fa + Fb) (U0a + U0b) (U1a + U1b) (Λa + Λb) l := fun l hl => by
    rcases Nat.even_or_odd' l with ⟨j, rfl | rfl⟩
    · have h := hX j (by omega)
      rw [← alt_even X Y j] at h
      exact (h.mono (by linarith) (by linarith) (by linarith) (by linarith)).ok k x0 s0
    · have h := hY j (by omega)
      rw [← alt_odd X Y j] at h
      exact (h.mono (by linarith) (by linarith) (by linarith) (by linarith)).ok k x0 s0
  have hss := substack_ss_uniform (alt X Y) k x0 s0 (2 * L) (by omega) (add_nonneg h0a h0b) (add_nonneg h1a h1b)
    (add_nonneg hΛa hΛb) hc1 hc2 le_rfl fun l hl _ => hok l hl
  exact ⟨hss, fun j hj => substack_xs_bound (alt X Y) k x0 s0 (2 * L) (add_nonneg hFa hFb) hok hj⟩

end TensorEngine.Rules.TrainedDeep
