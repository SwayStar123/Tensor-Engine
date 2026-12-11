import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveWindow

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Zero pivot: exact extension, empirical rank surrogate, or all-order dead-residual moments. -/
lemma active_zero_rows (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hz : P.pivot p k = 0) (hs : Invariant P v p F q k)
    (hb : SeedRates P v p F q k) :
    (∃ S : WindowSupport P v p F q (k+1), Reconstruction P v p F q S) ∧
      ReducedRates P v p F q (k+1) := by
  sorry

/-- Positive pivot: active-window leverage, restricted AC, smoothing drift and conditional fluctuation. -/
lemma active_positive_rows (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : Invariant P v p F q k)
    (hb : SeedRates P v p F q k) :
    (∃ S : WindowSupport P v p F q (k+1), Reconstruction P v p F q S) ∧
      ReducedRates P v p F q (k+1) := by
  obtain ⟨S, hS⟩ := hs.1
  obtain ⟨T, hT⟩ := positive_window_event h hl hk hp S hS hb
  exact ⟨positive_window_support h hk hp hS T hT, positive_window_reduced h hl hk hp hs hb T⟩

/-- Empty G-prefix and the initial scalar block. -/
lemma active_empty (h : Valid P p q K) : Invariant P v p F q 0 := by
  sorry

/-- The active-prefix induction is assembled once for all policies and width normalizations. -/
lemma active_prefix_induction (h : Valid P p q K) (hl : ActiveLimits P v p F K) :
    ∀ k ≤ K, Invariant P v p F q k := by
  intro k
  induction k with
  | zero => exact fun _ => active_empty h
  | succ k ih =>
    intro hk
    have hk' : k < K := hk
    have hs := ih (Nat.le_of_lt hk')
    have hb := active_seed_rates h hk' hs
    have hp : 0 ≤ P.pivot p k := integral_nonneg fun _ => sq_nonneg _
    obtain ⟨⟨S, hS⟩, hr⟩ :=
      hp.eq_or_lt.elim (fun hz => active_zero_rows h hl hk' hz.symm hs hb)
        (fun hp => active_positive_rows h hl hk' hp hs hb)
    exact ⟨⟨S,hS⟩, hr, active_scalar_block h hk' hs S hS hr⟩

/-- Pull back the window and scalar bounds along the whole-array resampling identity. -/
lemma tails_of_resampling (h : Valid P p q K) (c : C) {f : Row K × Row L → ℝ}
    (hlaw : ∀ n : PosProfile C, (matsLaw M (Width n)).map (P.run v n K) =
      (Limits.weightLaw (Width n) K).map (P.resampled v n))
    (hr : ∀ ε > (0 : ℝ), resRate F fun n => restrict P v p q n K ∩
      {E | ε ≤ |winAvg (n.1 c) (fun i =>
        f (P.mask c (P.resampled v n E i), P.scalars n (P.resampled v n E))) - P.realLimit p c f|})
    (hs : ScalarRates P v p F q K) :
    P.Tails F v K c f (fun _ => p) (restrictDraw P v p q K) := by
  sorry

/-- Terminal assembly from the shared prefix induction. -/
lemma active_master (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (c : C) {f : Row K × Row L → ℝ} (hf : Admitted P p q (P.classTest c f)) :
    P.Tails F v K c f (fun _ => p) (restrictDraw P v p q K) :=
  let hs := active_prefix_induction h hl K le_rfl
  tails_of_resampling h c (padded_resampled_law h le_rfl) (active_window_transfer hs c hf) hs.2.2

end TensorEngine.BorelFeedback.VarDim
