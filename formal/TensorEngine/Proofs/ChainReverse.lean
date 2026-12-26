/- REVERSE CHAIN: the gradient of reads L = Σ_{t<T} ⟨R_t, S_{t+1}⟩ of a recurrence S_{t+1} = F_t(S_t) is carried by the
   post-write adjoint G_T = 0, G_t = R_t + B_{t+1} G_{t+1} (B_t the step's pullback into its old state, at the base
   history): the write w_t receives G_t, an affine transition A_t receives G_t S_tᵀ, the initial state B_0 G_0
   (`gradient`, `affine_gradient`). For a seminorm the adjoint is a `ChainBound` chain (`adjoint_bound`), so
   `marginal`, `contractive` and `near_identity` bound it. Derivatives are `HasDerivAt` along arbitrary curves
   through 0; no invertibility or contraction assumed. -/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import TensorEngine.Proofs.ChainBound

noncomputable section

namespace TensorEngine.Chain.Reverse

open Finset

abbrev V (n : ℕ) := Fin n → ℝ
abbrev M (n m : ℕ) := Fin n → V m

variable {n m p : ℕ}

/-- The Frobenius pairing. -/
def pair (G X : M n m) : ℝ := ∑ i, ∑ j, G i j * X i j

/-- A matrix curve with derivative `D` at 0. -/
def Jet (X : ℝ → M n m) (D : M n m) : Prop := ∀ i j, HasDerivAt (fun z => X z i j) (D i j) 0

lemma fixed (X : M n m) : Jet (fun _ => X) 0 := fun _ _ => hasDerivAt_const _ _

@[simp] lemma pair_zero (G : M n m) : pair G 0 = 0 := by simp [pair]

@[simp] lemma zero_pair (X : M n m) : pair 0 X = 0 := by simp [pair]

lemma pair_add (G H X : M n m) : pair (G + H) X = pair G X + pair H X := by
  simp [pair, add_mul, sum_add_distrib]

lemma add_pair (G X Y : M n m) : pair G (X + Y) = pair G X + pair G Y := by
  simp [pair, mul_add, sum_add_distrib]

lemma pair_comm (X Y : M n m) : pair X Y = pair Y X :=
  sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_comm _ _

lemma pair_jet {R X : ℝ → M n m} {dR D : M n m} (hr : Jet R dR) (hx : Jet X D) :
    HasDerivAt (fun z => pair (R z) (X z)) (pair dR (X 0) + pair (R 0) D) 0 := by
  simp only [pair, ← sum_add_distrib]
  exact HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (hr i j).fun_mul (hx i j)

/-- A step's local derivative: each incoming curve's image has a derivative whose pairing with any covector `G`
    is the pullback `B (X 0) G` at the base state against the incoming tangent plus the parameters' share. -/
def Pull (F : ℝ → M n m → M p m) (B : M n m → M p m → M n m) (u : M n m → M p m → ℝ) : Prop :=
  ∀ X D, Jet X D → ∃ Y, Jet (fun z => F z (X z)) Y ∧ ∀ G, pair G Y = pair (B (X 0) G) D + u (X 0) G

/-- At a frozen state only the parameters' share remains. -/
lemma Pull.at_fixed {F : ℝ → M n m → M p m} {B : M n m → M p m → M n m} {u : M n m → M p m → ℝ} (hf : Pull F B u)
    (X : M n m) (G : M p m) : HasDerivAt (fun z => pair G (F z X)) (u X G) 0 := by
  obtain ⟨Y, hy, h⟩ := hf _ _ (fixed X)
  exact (pair_jet (fixed G) hy).congr_deriv (by simp [h])

def mm (A : M p n) (X : M n m) : M p m := fun i j => ∑ k, A i k * X k j

def tr (X : M n m) : M m n := fun i j => X j i

lemma mm_right (G : M p m) (A : M p n) (X : M n m) : pair G (mm A X) = pair (mm (tr A) G) X := by
  simp only [pair, mm, tr, mul_sum, sum_mul]
  calc ∑ i, ∑ j, ∑ k, G i j * (A i k * X k j) = ∑ i, ∑ k, ∑ j, G i j * (A i k * X k j) :=
        sum_congr rfl fun i _ => sum_comm
    _ = ∑ k, ∑ i, ∑ j, G i j * (A i k * X k j) := sum_comm
    _ = ∑ k, ∑ j, ∑ i, G i j * (A i k * X k j) := sum_congr rfl fun k _ => sum_comm
    _ = _ := sum_congr rfl fun k _ => sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring

lemma mm_left (G : M p m) (A : M p n) (X : M n m) : pair G (mm A X) = pair (mm G (tr X)) A := by
  simp only [pair, mm, tr, mul_sum, sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun k _ => sum_congr rfl fun j _ => by ring

/-- An affine step X ↦ A X + w: pullback Aᵀ, transition share G Xᵀ, write share G. -/
theorem affine {A : ℝ → M p n} {w : ℝ → M p m} {dA : M p n} {dw : M p m} (ha : Jet A dA) (hw : Jet w dw) :
    Pull (fun z X => mm (A z) X + w z) (fun _ => mm (tr (A 0))) (fun X G => pair (mm G (tr X)) dA + pair G dw) := by
  intro X D hx
  refine ⟨mm dA (X 0) + mm (A 0) D + dw, fun i j => ?_, fun G => ?_⟩
  · have h := HasDerivAt.fun_sum (u := univ) fun k _ => (ha i k).fun_mul (hx k j)
    rw [sum_add_distrib] at h
    exact h.fun_add (hw i j)
  · rw [add_pair, add_pair, mm_left G dA, mm_right G (A 0)]
    ring

/-- The adjoint after `d` reverse steps; the first applies the padding `B T` to zero. -/
def back (T : ℕ) (B : ℕ → M n m → M n m) (R : ℕ → M n m) : ℕ → M n m
  | 0 => 0
  | d + 1 => B (T - d) (back T B R d) + R (T - 1 - d)

/-- The post-write adjoint G_t, zero from T on. -/
def post (T : ℕ) (B : ℕ → M n m → M n m) (R : ℕ → M n m) (t : ℕ) : M n m := back T B R (T - t)

lemma post_eq {T t : ℕ} (B : ℕ → M n m → M n m) (R : ℕ → M n m) (ht : t < T) :
    post T B R t = B (t + 1) (post T B R (t + 1)) + R t := by
  rw [post, show T - t = T - (t + 1) + 1 by omega, back, show T - (T - (t + 1)) = t + 1 by omega,
    show T - 1 - (T - (t + 1)) = t by omega, post]

/-- **The reverse chain rule.** -/
theorem gradient (T : ℕ) (S R : ℕ → ℝ → M n m) (D₀ : M n m) (dR : ℕ → M n m) (F : ℕ → ℝ → M n m → M n m)
    (B : ℕ → M n m → M n m → M n m) (u : ℕ → M n m → M n m → ℝ) (h0 : Jet (S 0) D₀)
    (hT : B T (S T 0) 0 = 0) (hs : ∀ t < T, S (t + 1) = fun z => F t z (S t z))
    (hf : ∀ t < T, Pull (F t) (B t) (u t)) (hr : ∀ t < T, Jet (R t) (dR t)) :
    let G := post T (fun t => B t (S t 0)) (fun t => R t 0)
    HasDerivAt (fun z => ∑ t ∈ range T, pair (R t z) (S (t + 1) z))
      (pair (B 0 (S 0 0) (G 0)) D₀ + ∑ t ∈ range T, (pair (dR t) (S (t + 1) 0) + u t (S t 0) (G t))) 0 := by
  intro G
  -- each prefix: one state tangent, with the open boundary term subtracted
  have aux : ∀ k ≤ T, ∃ D, Jet (S k) D ∧ HasDerivAt (fun z => ∑ t ∈ range k, pair (R t z) (S (t + 1) z))
      (pair (B 0 (S 0 0) (G 0)) D₀ + ∑ t ∈ range k, (pair (dR t) (S (t + 1) 0) + u t (S t 0) (G t))
        - pair (B k (S k 0) (G k)) D) 0 := by
    intro k hk
    induction k with
    | zero => exact ⟨D₀, h0, by simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)⟩
    | succ k ih =>
      obtain ⟨D, hd, hl⟩ := ih (by omega)
      obtain ⟨Y, hy, hp⟩ := hf k hk _ _ hd
      replace hy : Jet (S (k + 1)) Y := by rw [hs k hk]; exact hy
      have hc : pair (B (k + 1) (S (k + 1) 0) (G (k + 1))) Y + pair (R k 0) Y =
          pair (B k (S k 0) (G k)) D + u k (S k 0) (G k) := by
        rw [← pair_add, ← post_eq (fun t => B t (S t 0)) _ hk]
        exact hp (G k)
      refine ⟨Y, hy, ?_⟩
      simp only [sum_range_succ]
      exact (hl.fun_add (pair_jet (hr k hk) hy)).congr_deriv (by linarith)
  obtain ⟨D, _, hl⟩ := aux T le_rfl
  have hz : G T = 0 := by simp [G, post, back]
  simpa [hz, hT] using hl

/-- Dense transitions, writes, reads and the initial state varying together. -/
theorem affine_gradient (T : ℕ) (S R w : ℕ → ℝ → M n m) (A : ℕ → ℝ → M n n) (D₀ : M n m) (dR dw : ℕ → M n m)
    (dA : ℕ → M n n) (h0 : Jet (S 0) D₀) (hs : ∀ t < T, S (t + 1) = fun z => mm (A t z) (S t z) + w t z)
    (ha : ∀ t < T, Jet (A t) (dA t)) (hw : ∀ t < T, Jet (w t) (dw t)) (hr : ∀ t < T, Jet (R t) (dR t)) :
    let G := post T (fun t => mm (tr (A t 0))) (fun t => R t 0)
    HasDerivAt (fun z => ∑ t ∈ range T, pair (R t z) (S (t + 1) z))
      (pair (mm (tr (A 0 0)) (G 0)) D₀ + ∑ t ∈ range T,
        (pair (dR t) (S (t + 1) 0) + (pair (mm (G t) (tr (S t 0))) (dA t) + pair (G t) (dw t)))) 0 :=
  gradient T S R D₀ dR _ (fun t _ => mm (tr (A t 0))) _ h0 (by funext i j; simp [mm]) hs (fun t ht => affine (ha t ht) (hw t ht)) hr

/-- **The adjoint is a chain.** With a subadditive gauge `N` (a seminorm, for a size bound) and the pullbacks after
    the first write contracting by ρ (`ρ d` for `B (T - d)`), N(G_t) is at most the chain response to the reads from
    t on; `Chain.marginal`, `Chain.contractive` and `Chain.near_identity` then bound it. -/
theorem adjoint_bound (T : ℕ) (B : ℕ → M n m → M n m) (R : ℕ → M n m) (N : M n m → ℝ) (ρ : ℕ → ℝ)
    (nz : N 0 = 0) (tri : ∀ X Y, N (X + Y) ≤ N X + N Y) (hρ : ∀ d, 0 ≤ ρ d) (hT : B T 0 = 0)
    (hb : ∀ d, 0 < d → d < T → ∀ X, N (B (T - d) X) ≤ ρ d * N X) (t : ℕ) :
    N (post T B R t) ≤ response ρ (fun d => if d = 0 ∨ T < d then 0 else N (R (T - d))) (T - t) := by
  refine chain_bound (e := fun d => N (back T B R d)) hρ (by simp [back, nz]) fun d hd => ?_
  simp only [back, show ¬(d + 1 = 0 ∨ T < d + 1) by omega, ite_false, show T - (d + 1) = T - 1 - d by omega]
  refine (tri _ _).trans (add_le_add ?_ le_rfl)
  rcases Nat.eq_zero_or_pos d with rfl | hd0
  · simp [back, hT, nz]
  · exact hb d hd0 (by omega) _

end TensorEngine.Chain.Reverse
