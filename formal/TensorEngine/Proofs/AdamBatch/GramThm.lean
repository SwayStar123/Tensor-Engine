/- The pivots of all uses of W for a batch with a nonsingular input Gram matrix (a nonsingular Gram matrix makes act'
   separate the inputs, `ridgeSep_of_gram`, so `sep_pivots` applies) and a non-vacuity witness: for every batch size
   B ≥ 1 the standard basis vectors of ℝ^B have Gram matrix the identity. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.SepThm

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-- **A nonsingular Gram matrix and act' never 0: act' separates the inputs** (the relation at a single point already
    contradicts the linear independence of the inputs). -/
lemma ridgeSep_of_gram (hK : (Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0)
    (hdact : ∀ x, c.dact x ≠ 0) : RidgeSep c.dact c.xs c.B := by
  intro b hb β R hrel
  obtain ⟨w, -, hw⟩ := hrel 0
  have h := dual_zero hK (fun i => if i = b then c.dact (h1of c w b) else if i < b then -(β i * c.dact (h1of c w i))
    else 0) (fun k => by
      have hk : c.dact (h1of c w b) * c.xs b k = ∑ i ∈ range b, β i * c.dact (h1of c w i) * c.xs i k := hw k
      rw [sum_ycoef c.B b hb _ _ (fun i => c.xs i k), hk]
      exact sub_eq_zero.2 (sum_congr rfl fun i _ => by ring)) b hb
  simp only [if_true] at h
  exact hdact _ h

/-- **A nonsingular Gram matrix makes the inputs nonzero and pairwise distinct up to sign.** -/
lemma signDistinct_of_gram (hK : (Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0) :
    SignDistinct c.B c.xs := by
  have two : ∀ a < c.B, ∀ b < c.B, a ≠ b → ∀ (s : ℝ) (k : Fin d), ∑ i ∈ range c.B,
      (if i = a then (1 : ℝ) else if i = b then s else 0) * c.xs i k = c.xs a k + s * c.xs b k := by
    intro a ha b hb hab s k
    have e : ∀ i, (if i = a then (1 : ℝ) else if i = b then s else 0) * c.xs i k
        = (if i = a then c.xs a k else 0) + (if i = b then s * c.xs b k else 0) := by
      intro i
      by_cases h1 : i = a
      · subst h1
        simp [hab]
      · by_cases h2 : i = b
        · subst h2
          simp [h1]
        · simp [h1, h2]
    rw [sum_congr rfl fun i _ => e i, sum_add_distrib, sum_ite_eq', sum_ite_eq', if_pos (mem_range.2 ha),
      if_pos (mem_range.2 hb)]
  refine ⟨fun b hb h0 => ?_, fun a ha b hb hab => ⟨fun he => ?_, fun he => ?_⟩⟩
  · have := dual_zero hK (fun i => if i = b then 1 else 0) (fun k => by
      rw [sum_eq_single b (fun i _ hi => by rw [if_neg hi, zero_mul]) (fun h => absurd (mem_range.2 hb) h),
        if_pos rfl, one_mul, h0]
      rfl) b hb
    simp at this
  · have := dual_zero hK _ (fun k => by rw [two a ha b hb hab (-1) k, he]; ring) a ha
    simp at this
  · have := dual_zero hK _ (fun k => by rw [two a ha b hb hab 1 k, he, Pi.neg_apply]; ring) a ha
    simp at this

section Thm

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hK : (Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0)
  (hact : ∀ x, HasDerivAt c.act (c.dact x) x) (hη : c.η ≠ 0) (hdact : ∀ x, c.dact x ≠ 0)
  (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ t ≤ T, ∀ b < c.B, c.dl b (fLim c T Fs Gs t b) ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hF hG hK hact hη hdact hdact2 hdl hβ0 hβ1

/-- **The pivots of all uses of W are nonzero for a batch with a nonsingular Gram matrix**: the forward and the
    transposed use of every slot (t ≤ T, b < B). Hypotheses: Reg c; K nonsingular (so d ≥ B); act differentiable with
    derivative act' never 0 and not constant; η ≠ 0; ℓ_b' nonzero at the limit outputs; 0 ≤ β₁ < 1. -/
theorem gram_pivots : ∀ t ≤ T, ∀ b < c.B, (limP c T Fs Gs).piv (fI c.B d t b) ∧ (limP c T Fs Gs).piv (bI c.B d t b) :=
  sep_pivots hc hF hG (ridgeSep_of_gram hK hdact) hact hη hdact hdact2 hdl hβ0 hβ1

end Thm

/-! ### Non-vacuity witness -/

/-- The inputs e_0, .., e_(B−1) of ℝ^B. -/
def basisXs (B : ℕ) : ℕ → Fin B → ℝ := fun b k => if (k : ℕ) = b then 1 else 0

/-- For every batch size B ≥ 1 the Gram matrix of the standard basis is the identity, so nonsingular: the Gram hypothesis
    is met on the whole ray B → ∞ (with d = B). -/
theorem gram_witness_det {B : ℕ} (hB : 0 < B) :
    (Matrix.of fun a b : Fin B => ∑ j, basisXs B a j * basisXs B b j).det ≠ 0 := by
  have hK : (Matrix.of fun a b : Fin B => ∑ j, basisXs B a j * basisXs B b j) = 1 := by
    ext a b
    simp only [basisXs, Matrix.of_apply, Matrix.one_apply]
    rw [Finset.sum_eq_single a]
    · by_cases h : a = b
      · subst h; simp
      · have : (a : ℕ) ≠ b := fun h' => h (Fin.ext h')
        simp [h, this]
    · intro k _ hk
      have : (k : ℕ) ≠ a := fun h => hk (Fin.ext h)
      simp [this]
    · intro h
      exact absurd (Finset.mem_univ a) h
  rw [hK, Matrix.det_one]
  exact one_ne_zero

end TensorEngine.Programs.AdamBatch
