import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedAdmission

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Transfer after exact/dead reconstruction or the event-restricted cutoff. -/
lemma active_window_transfer (h : Valid P p q K) (hk : k ≤ K)
    (hs : Invariant P v p F q k) (c : C) {f : Row k × Row L → ℝ}
    (hf : Admitted P p q (P.classTest c f)) :
    ∀ ε > (0 : ℝ), resRate F fun n => restrict P v p q n k ∩
      {E | ε ≤ |winAvg (n.1 c) (fun i =>
        f (P.mask c (P.resampled v n E i), P.scalars n (P.resampled v n E))) -
          P.realLimit p c f|} := by
  sorry

/-- Products and moment envelopes give the window seeds at their input/output classes. -/
lemma active_seed_rates (h : Valid P p q K) (hk : k < K)
    (hs : Invariant P v p F q k) : SeedRates P v p F q k := by
  intro t ht ε hε
  have hr := active_window_transfer h hk.le hs t.1 (f := t.2) (active_seed_admitted h hk t ht) ε hε
  have he (u : Row k) (θ : Row L) : t.2 (P.mask t.1 u, θ) = t.2 (u, θ) :=
    congrFun (seed_class_mask t ht) (u, θ)
  simp only [Program.realLimit, he] at hr
  cases q <;> exact hr

/-- Propagate scalar moments in their own windows after the next G-coordinate is available. -/
lemma active_scalar_block (h : Valid P p q K) (hk : k < K)
    (hs : Invariant P v p F q k) (S : WindowSupport P v p F q (k+1))
    (hr : Reconstruction P v p F q S) (ht : ReducedRates P v p F q (k+1)) :
    ScalarRates P v p F q (k+1) := by
  sorry

end TensorEngine.BorelFeedback.VarDim
