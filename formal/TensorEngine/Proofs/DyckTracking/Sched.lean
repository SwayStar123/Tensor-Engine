import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCore
import Mathlib.Topology.Algebra.Order.LiminfLimsup

/-! The forward-tolerance schedule over the scalars in program order, and its two instantiations. -/

open Filter Finset Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim

variable {C : Type} {M L k : ℕ} {U : Usage C M L}

/-- The running tolerance `τ` after each scalar in program order: a moment multiplies it by its fitted-chain constant at
size `X`, a map applies its modulus. -/
structure Sched (U : Usage C M L) (ε₀ X : ℝ) (Cm : Fin L → ℝ) (cm : Fin L → ℕ) (ω : Fin L → ℝ → ℝ) where
  τ : ℕ → ℝ
  τ0 : τ 0 = ε₀
  mom : ∀ ℓ ψ, U.skeleton.scalar ℓ = .moment ψ → τ (ℓ.val + 1) = max (τ ℓ.val) (Cm ℓ * X ^ cm ℓ * τ ℓ.val)
  map : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → τ (ℓ.val + 1) = max (τ ℓ.val) (ω ℓ (τ ℓ.val))

/-- The recursion of a schedule, constant after the last scalar. -/
def Sched.run (U : Usage C M L) (ε₀ X : ℝ) (Cm : Fin L → ℝ) (cm : Fin L → ℕ) (ω : Fin L → ℝ → ℝ) : ℕ → ℝ
  | 0 => ε₀
  | n + 1 =>
    if h : n < L then
      match U.skeleton.scalar ⟨n, h⟩ with
      | .moment _ => max (Sched.run U ε₀ X Cm cm ω n) (Cm ⟨n, h⟩ * X ^ cm ⟨n, h⟩ * Sched.run U ε₀ X Cm cm ω n)
      | .map _ => max (Sched.run U ε₀ X Cm cm ω n) (ω ⟨n, h⟩ (Sched.run U ε₀ X Cm cm ω n))
    else Sched.run U ε₀ X Cm cm ω n

/-- Every start, size, constants and moduli have a schedule; the cap `τ L ≤ εc` is a hypothesis where it is used. -/
def Sched.ofData (U : Usage C M L) (ε₀ X : ℝ) (Cm : Fin L → ℝ) (cm : Fin L → ℕ) (ω : Fin L → ℝ → ℝ) :
    Sched U ε₀ X Cm cm ω where
  τ := Sched.run U ε₀ X Cm cm ω
  τ0 := rfl
  mom ℓ ψ hs := by simp [Sched.run, ℓ.2, hs]
  map ℓ Φ hs := by simp [Sched.run, ℓ.2, hs]

/-- The number of scalars executed by step `k`. -/
def cnt (U : Usage C M L) (k : ℕ) : ℕ := (univ.filter fun ℓ : Fin L => U.skeleton.time ℓ ≤ k).card

lemma cnt_le (k : ℕ) : cnt U k ≤ L := (card_le_univ _).trans_eq (Fintype.card_fin L)

lemma cnt_mono {k k' : ℕ} (h : k ≤ k') : cnt U k ≤ cnt U k' :=
  card_le_card fun _ hℓ => mem_filter.2 ⟨mem_univ _, (mem_filter.1 hℓ).2.trans h⟩

lemma cnt_eq (h : ∀ ℓ : Fin L, U.skeleton.time ℓ ≤ k) : cnt U k = L := by
  rw [cnt, filter_true_of_mem fun ℓ _ => h ℓ, card_univ, Fintype.card_fin]

/-- The scalars of time at most `k` are the first `cnt k`, because the time is monotone. -/
lemma lt_cnt_iff (k : ℕ) (ℓ : Fin L) : ℓ.val < cnt U k ↔ U.skeleton.time ℓ ≤ k := by
  constructor
  · intro h
    by_contra hk
    have hsub : univ.filter (fun j : Fin L => U.skeleton.time j ≤ k) ⊆ Iio ℓ := fun j hj => by
      refine mem_Iio.2 (lt_of_not_ge fun hl => hk ((U.skeleton.ordered hl).trans (mem_filter.1 hj).2))
    have := card_le_card hsub
    rw [Fin.card_Iio] at this
    exact absurd h (not_lt.2 this)
  · intro h
    have hsub : Iic ℓ ⊆ univ.filter (fun j : Fin L => U.skeleton.time j ≤ k) := fun j hj =>
      mem_filter.2 ⟨mem_univ _, (U.skeleton.ordered (mem_Iic.1 hj)).trans h⟩
    have := card_le_card hsub
    rw [Fin.card_Iic] at this
    exact this

namespace Sched

variable {ε₀ X : ℝ} {Cm : Fin L → ℝ} {cm : Fin L → ℕ} {ω : Fin L → ℝ → ℝ} (σ : Sched U ε₀ X Cm cm ω)

include σ in
lemma le_succ {n : ℕ} (hn : n < L) : σ.τ n ≤ σ.τ (n + 1) := by
  cases hs : U.skeleton.scalar ⟨n, hn⟩ with
  | moment ψ => exact (σ.mom ⟨n, hn⟩ ψ hs).symm ▸ le_max_left _ _
  | map Φ => exact (σ.map ⟨n, hn⟩ Φ hs).symm ▸ le_max_left _ _

lemma mono {m n : ℕ} (hmn : m ≤ n) (hn : n ≤ L) : σ.τ m ≤ σ.τ n := by
  induction n, hmn using Nat.le_induction with
  | base => exact le_rfl
  | succ n hmn ih => exact (ih (n.le_succ.trans hn)).trans (σ.le_succ hn)

lemma tol_nonneg (h0 : 0 ≤ ε₀) {n : ℕ} (hn : n ≤ L) : 0 ≤ σ.τ n := by
  have := σ.mono n.zero_le hn
  rw [σ.τ0] at this
  exact h0.trans this

lemma tol_le_cap {εc : ℝ} (hc : σ.τ L ≤ εc) {n : ℕ} (hn : n ≤ L) : σ.τ n ≤ εc := (σ.mono hn le_rfl).trans hc

/-- The tolerance of the vector steps at step `k`: after every scalar of time at most `k`. -/
def ev (k : ℕ) : ℝ := σ.τ (cnt U k)

lemma ev_mono {k k' : ℕ} (h : k ≤ k') : σ.ev k ≤ σ.ev k' := σ.mono (cnt_mono h) (cnt_le k')

lemma ev_le_cap {εc : ℝ} (hc : σ.τ L ≤ εc) (k : ℕ) : σ.ev k ≤ εc := σ.tol_le_cap hc (cnt_le k)

lemma le_ev (k : ℕ) : ε₀ ≤ σ.ev k := by
  have := σ.mono (Nat.zero_le (cnt U k)) (cnt_le k)
  rwa [σ.τ0] at this

/-- The tolerance after a scalar of time at most `k` is within the tolerance of step `k`. -/
lemma succ_le_ev {k : ℕ} {ℓ : Fin L} (h : U.skeleton.time ℓ ≤ k) : σ.τ (ℓ.val + 1) ≤ σ.ev k :=
  σ.mono ((lt_cnt_iff k ℓ).2 h) (cnt_le k)

/-- Polynomial multipliers `K j * X ^ e j` of the moments and maps give `τ L` a polynomial multiple of `ε₀` (the
schedule of the feedback tracking rate, `Prime.lean`). -/
lemma le_poly (h0 : 0 ≤ ε₀) (hX : 1 ≤ X) (K : ℕ → ℝ) (e : ℕ → ℕ) (hK : ∀ j, 0 ≤ K j)
    (hmom : ∀ ℓ ψ, U.skeleton.scalar ℓ = .moment ψ → Cm ℓ * X ^ cm ℓ ≤ K ℓ * X ^ e ℓ)
    (hmap : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → ∀ t, 0 ≤ t → ω ℓ t ≤ K ℓ * X ^ e ℓ * t) :
    σ.τ L ≤ (∏ j ∈ range L, max 1 (K j)) * X ^ (∑ j ∈ range L, e j) * ε₀ := by
  have hX0 : 0 ≤ X := zero_le_one.trans hX
  suffices H : ∀ n, n ≤ L → σ.τ n ≤ (∏ j ∈ range n, max 1 (K j)) * X ^ (∑ j ∈ range n, e j) * ε₀ from H L le_rfl
  intro n
  induction n with
  | zero =>
    intro _
    simp [σ.τ0]
  | succ n ih =>
    intro hn
    have hnL : n < L := hn
    have hQ := ih (Nat.le_succ n |>.trans hn)
    have ht := σ.tol_nonneg h0 (Nat.le_succ n |>.trans hn)
    set Q := (∏ j ∈ range n, max 1 (K j)) * X ^ (∑ j ∈ range n, e j) * ε₀ with hQd
    have hQ0 : 0 ≤ Q := ht.trans hQ
    have hm1 : 1 ≤ max 1 (K n) := le_max_left _ _
    have hXe : 1 ≤ X ^ e n := one_le_pow₀ hX
    have hT : Q * (max 1 (K n) * X ^ e n) ≤
        (∏ j ∈ range (n + 1), max 1 (K j)) * X ^ (∑ j ∈ range (n + 1), e j) * ε₀ := by
      rw [prod_range_succ, sum_range_succ, pow_add, hQd]
      apply le_of_eq
      ring
    have hKX : K n * X ^ e n * σ.τ n ≤ Q * (max 1 (K n) * X ^ e n) :=
      calc K n * X ^ e n * σ.τ n ≤ K n * X ^ e n * Q :=
            mul_le_mul_of_nonneg_left hQ (mul_nonneg (hK n) (pow_nonneg hX0 _))
        _ ≤ Q * (max 1 (K n) * X ^ e n) := by
          have := le_max_right 1 (K n)
          nlinarith [mul_nonneg hQ0 (sub_nonneg.2 this), pow_nonneg hX0 (e n)]
    have hQT : Q ≤ Q * (max 1 (K n) * X ^ e n) := by
      nlinarith [mul_nonneg hQ0 (sub_nonneg.2 hm1), mul_nonneg hQ0 (sub_nonneg.2 hXe)]
    refine le_trans ?_ hT
    cases hs : U.skeleton.scalar ⟨n, hnL⟩ with
    | moment ψ =>
      rw [show n + 1 = (⟨n, hnL⟩ : Fin L).val + 1 from rfl, σ.mom ⟨n, hnL⟩ ψ hs]
      exact max_le (hQ.trans hQT) (le_trans (mul_le_mul_of_nonneg_right (hmom ⟨n, hnL⟩ ψ hs) ht) hKX)
    | map Φ =>
      rw [show n + 1 = (⟨n, hnL⟩ : Fin L).val + 1 from rfl, σ.map ⟨n, hnL⟩ Φ hs]
      exact max_le (hQ.trans hQT) (le_trans (hmap ⟨n, hnL⟩ Φ hs _ ht) hKX)

end Sched

/-- A common modulus `ω` of the maps and a tolerance `ε₀ → 0` at bounded size give `τ L → 0` (the schedule of
the Dyck-region tracking theorem, `FbCont.lean`). -/
theorem Sched.tendsto_zero {ι : Type*} {l : Filter ι} {Cm : Fin L → ℝ} {cm : Fin L → ℕ} {ω : Fin L → ℝ → ℝ}
    {ε₀ X : ι → ℝ} (σ : ∀ n, Sched U (ε₀ n) (X n) Cm cm ω) (h0 : ∀ n, 0 ≤ ε₀ n)
    (hε : Tendsto ε₀ l (𝓝 0)) {X₀ : ℝ} (hX : ∀ n, 0 ≤ X n ∧ X n ≤ X₀)
    (hω : ∀ ℓ Φ, U.skeleton.scalar ℓ = .map Φ → Tendsto (ω ℓ) (𝓝[≥] 0) (𝓝 0)) :
    Tendsto (fun n => (σ n).τ L) l (𝓝 0) := by
  suffices H : ∀ m, m ≤ L → Tendsto (fun n => (σ n).τ m) l (𝓝 0) from H L le_rfl
  intro m
  induction m with
  | zero =>
    intro _
    simpa [fun n => (σ n).τ0] using hε
  | succ m ih =>
    intro hm
    have hmL : m < L := hm
    have ih' := ih (Nat.le_succ m |>.trans hm)
    have hnn (n) : 0 ≤ (σ n).τ m := (σ n).tol_nonneg (h0 n) (Nat.le_succ m |>.trans hm)
    cases hs : U.skeleton.scalar ⟨m, hmL⟩ with
    | moment ψ =>
      have hb (n) : (σ n).τ (m + 1) ≤ (1 + |Cm ⟨m, hmL⟩| * X₀ ^ cm ⟨m, hmL⟩) * (σ n).τ m := by
        rw [show m + 1 = (⟨m, hmL⟩ : Fin L).val + 1 from rfl, (σ n).mom ⟨m, hmL⟩ ψ hs]
        have hc : Cm ⟨m, hmL⟩ * X n ^ cm ⟨m, hmL⟩ * (σ n).τ m ≤ |Cm ⟨m, hmL⟩| * X₀ ^ cm ⟨m, hmL⟩ * (σ n).τ m :=
          mul_le_mul_of_nonneg_right ((mul_le_mul (le_abs_self _) (pow_le_pow_left₀ (hX n).1 (hX n).2 _)
            (pow_nonneg (hX n).1 _) (abs_nonneg _))) (hnn n)
        refine max_le ?_ (hc.trans ?_) <;> nlinarith [hnn n, mul_nonneg (abs_nonneg (Cm ⟨m, hmL⟩))
          (mul_nonneg (pow_nonneg ((hX n).1.trans (hX n).2) (cm ⟨m, hmL⟩)) (hnn n))]
      exact squeeze_zero (fun n => (hnn n).trans ((σ n).le_succ hmL)) hb (by simpa using ih'.const_mul _)
    | map Φ =>
      have h1 : Tendsto (fun n => (σ n).τ m) l (𝓝[≥] 0) := tendsto_nhdsWithin_iff.2 ⟨ih', Eventually.of_forall hnn⟩
      have := ih'.max ((hω ⟨m, hmL⟩ Φ hs).comp h1)
      simp only [max_self] at this
      refine this.congr fun n => ?_
      rw [show m + 1 = (⟨m, hmL⟩ : Fin L).val + 1 from rfl, (σ n).map ⟨m, hmL⟩ Φ hs]
      rfl

end TensorEngine.DyckTracking
