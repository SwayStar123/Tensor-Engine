import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- The finite profile gives these resampled and executed arrays the same joint law. -/
lemma padded_resampled_law (h : Valid P p q K) (hk : k ≤ K) (n : PosProfile C) :
    (matsLaw M (Width n)).map (P.run v n k) =
      (Limits.weightLaw (Width n) k).map (P.resampled v n) := by
  sorry

/-- Transfer after exact/dead reconstruction or the event-restricted cutoff. -/
lemma active_window_transfer (hs : Invariant P v p F q k) (c : C) {f : Row k × Row L → ℝ}
    (hf : Admitted P p q (P.classTest c f)) :
    ∀ ε > (0 : ℝ), resRate F fun n => restrict P v p q n k ∩
      {E | ε ≤ |winAvg (n.1 c) (fun i =>
        f (P.mask c (P.resampled v n E i), P.scalars n (P.resampled v n E))) -
          P.realLimit p c f|} := by
  sorry

/-- The seed tuple comprises both retained Grams, same/cross regressors and the opposite fourth moment. -/
def SeedTests (P : Program C M L) (p : Scales) (k : ℕ) : Set (C × (Row k × Row L → ℝ)) :=
  let X := P.keep p k (cls P.mat P.tr k)
  let U := P.keep p k (oppClass P.mat P.tr k)
  let x := fun a (u : Row k × Row L) =>
    if h : a ≤ k then p.σ a * P.gate a (GenX.restrRow h u.1) u.2 else 0
  {t | (t.1 = P.inputClass k ∧
    ((∃ a ∈ insert k X, ∃ b ∈ insert k X, t.2 = fun u => x a u * x b u) ∨
     (∃ a ∈ U, ∃ b ∈ insert k X, t.2 = fun u => eg u.1 a * x b u))) ∨
    (t.1 = P.outputClass k ∧
    ((∃ a ∈ U, ∃ b ∈ U, t.2 = fun u => x a u * x b u) ∨
      t.2 = fun u => (∑ a ∈ U, x a u ^ 2) ^ 2))}

/-- The seed window averages converge before intersecting the next rank condition. -/
def SeedRates (P : Program C M L) (v : Convention) (p : Scales)
    (F : Filter (PosProfile C)) (q : StagePolicy L) (k : ℕ) : Prop :=
  ∀ t ∈ SeedTests P p k, ∀ ε > (0 : ℝ), resRate F fun n =>
    restrict P v p q n k ∩ {E | ε ≤ |winAvg (n.1 t.1)
      (fun i => t.2 (P.resampled v n E i, P.scalars n (P.resampled v n E))) -
        ∫ u, t.2 (u, (P.pop p k).θ) ∂(P.pop p k).law|}

/-- Products and moment envelopes give the window seeds at their input/output classes. -/
lemma active_seed_rates (h : Valid P p q K) (hk : k < K)
    (hs : Invariant P v p F q k) : SeedRates P v p F q k := by
  sorry

/-- Propagate scalar moments in their own windows after the next G-coordinate is available. -/
lemma active_scalar_block (h : Valid P p q K) (hk : k < K)
    (hs : Invariant P v p F q k) (S : WindowSupport P v p F q (k+1))
    (hr : Reconstruction P v p F q S) (ht : ReducedRates P v p F q (k+1)) :
    ScalarRates P v p F q (k+1) := by
  sorry

end TensorEngine.BorelFeedback.VarDim
