import TensorEngine.Proofs.BorelFeedback.VarDim.WindowTransfer

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L) (v : Convention) (p : Scales) (F : Filter (PosProfile C))

/-- Earlier retained same-orientation uses. -/
abbrev sameBasis (k : ℕ) := P.keep p k (cls P.mat P.tr k)

/-- Earlier retained opposite-orientation uses. -/
abbrev oppBasis (k : ℕ) := P.keep p k (oppClass P.mat P.tr k)

/-- The active-window structural event where the P76 conditional Gaussian formula has positive variance. -/
structure PositiveWindow (q : StagePolicy L) (k : ℕ) where
  event : ∀ n : PosProfile C, Set (Fin (Width n) → Row k)
  measurable : ∀ n, MeasurableSet (event n)
  rare : resRate F fun n => restrict P v p q n k \ event n
  fullBasis : ∀ n E, E ∈ event n →
    GoodPrefix P.mat P.tr (P.paddedWith v n (fun _ => none)) (sameBasis P p k) (oppBasis P p k) E
  leverage : ∀ n E, E ∈ event n → ∀ i,
    projU (GenX.xin (P.paddedWith v n (fun _ => none)) (P.resampled v n E)) (oppBasis P p k) i i ≤ 1/2

/-- Active-window leverage bound uses the fourth moment of the unpadded rows, not the outer width. -/
lemma leverage_active_window {n d r : ℕ} (hr : 0 < r) (hrn : r ≤ n)
    (U : Matrix (Fin n) (Fin d) ℝ) (hU : ∀ i, r ≤ i.val → ∀ j, U i j = 0)
    (D : Matrix (Fin d) (Fin d) ℝ) (hD : D = (1 / (r : ℝ)) • (Uᵀ * U))
    {H B : ℝ} (hH : 0 ≤ H) (hB : 0 ≤ B)
    (hi : ∀ x : Row d, dotProduct x (D⁻¹ *ᵥ x) ≤ 2 * H * ∑ j, x j ^ 2)
    (hm : winAvg r (fun i => (∑ j, U i j ^ 2) ^ 2) ≤ B) :
    ∀ i, ((1 / (r : ℝ)) • (U * D⁻¹ * Uᵀ)) i i ≤ 2 * H * √B / √(r : ℝ) := by
  sorry

variable {P v p F} {q : StagePolicy L}

/-- Seed limits and active leverage yield the structural event. -/
lemma positive_window_event (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (S : WindowSupport P v p F q k)
    (hS : Reconstruction P v p F q S) (hb : SeedRates P v p F q k) :
    ∃ T : PositiveWindow P v p F q k, ∀ n, T.event n ⊆ S.good n := by
  sorry

/-- Conditional row densities extend restricted AC, and the old reconstruction is unchanged. -/
lemma positive_window_support (h : Valid P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupport P v p F q k} (hS : Reconstruction P v p F q S)
    (T : PositiveWindow P v p F q k) (hT : ∀ n, T.event n ⊆ S.good n) :
    ∃ S' : WindowSupport P v p F q (k+1), Reconstruction P v p F q S' := by
  sorry

/-- The Gaussian one-coordinate test kernel, lifted from the class's retained coordinates. -/
def windowConditionalTest {k : ℕ} (c : C) (g : Row (Fintype.card ↑(classPos P p (k+1) c)) → ℝ)
    (n : PosProfile C) (E : Fin (Width n) → Row k) (i : Fin (Width n)) (z : ℝ) : ℝ :=
  condF P.mat P.tr (P.paddedWith v n (fun _ => none)) (sameBasis P p k) (oppBasis P p k)
    (g ∘ pick (classPos P p (k+1) c)) E i z

/-- The conditional row mean on the active output window. -/
def windowConditionalMean {k : ℕ} (c : C) (g : Row (Fintype.card ↑(classPos P p (k+1) c)) → ℝ)
    (n : PosProfile C) (E : Fin (Width n) → Row k) : ℝ :=
  winAvg (n.1 c) fun i => ∫ z, windowConditionalTest (P := P) (p := p) (v := v) c g n E i z ∂gaussianReal 0 1

/-- Moment cutoff for projected innovation concentration on an active window. -/
lemma positive_window_moments (h : Valid P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    (hs : Invariant P v p F q k) (T : PositiveWindow P v p F q k)
    {g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ}
    (hm : Measurable g) (hg : PolyBounded g) (s : ℕ) :
    ∃ H : ℝ, ∃ B : ∀ n : PosProfile C, Set (Fin (Width n) → Row k),
      (∀ n, MeasurableSet (B n) ∧ B n ⊆ T.event n) ∧ resRate F (fun n => T.event n \ B n) ∧
      ∀ n E, E ∈ B n →
        (∀ i, MemLp (windowConditionalTest (P := P) (p := p) (v := v) (P.outputClass k) g n E i)
          (4*s+4 : ℕ) (gaussianReal 0 1)) ∧
        winAvg (n.1 (P.outputClass k)) (fun i => ∫ z,
          |windowConditionalTest (P := P) (p := p) (v := v) (P.outputClass k) g n E i z| ^ (4*s+4)
          ∂gaussianReal 0 1) ≤ H := by
  sorry

/-- Six-term smoothing transfer of the conditional mean, using the class-masked oscillation bounds. -/
lemma positive_window_bias (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : Invariant P v p F q k) (hb : SeedRates P v p F q k)
    (T : PositiveWindow P v p F q k)
    {g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ}
    (hm : Measurable g) (hg : PolyBounded g) :
    ∀ ε > (0 : ℝ), resRate F fun n => T.event n ∩ {E |
      ε ≤ |windowConditionalMean (P := P) (p := p) (v := v) (P.outputClass k) g n E -
          ∫ u, g u ∂classPosLaw P p (k+1) (P.outputClass k)|} := by
  sorry

/-- Tail assembly for the projected innovation and the off-output class, which ignores the new coordinate. -/
lemma positive_window_reduced (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : Invariant P v p F q k) (hb : SeedRates P v p F q k)
    (T : PositiveWindow P v p F q k) : ReducedRates P v p F q (k+1) := by
  sorry

end TensorEngine.BorelFeedback.VarDim
