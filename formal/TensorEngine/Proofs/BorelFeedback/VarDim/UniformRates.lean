import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Assemble the family prefix steps once, independently of the row-test growth class. -/
lemma active_prefix_of_steps {D : WindowFamily C L} {T : (j : ℕ) → (Row j → ℝ) → Prop}
    (h0 : FamilyInvariant (D := D) (P := P) (v := v) (p := p) T q 0)
    (hs : ∀ k < K, FamilyInvariant (D := D) (P := P) (v := v) (p := p) T q k →
      FamilyInvariant (D := D) (P := P) (v := v) (p := p) T q (k+1)) :
    ∀ k ≤ K, FamilyInvariant (D := D) (P := P) (v := v) (p := p) T q k := by
  intro k
  induction k with
  | zero => exact fun _ => h0
  | succ k ih => exact fun hk => hs k hk (ih (Nat.le_of_lt hk))

lemma seeded_onlyInitial {J : Finset (Fin L)} {B : Set (Row L)} {x₀ : Row L}
    (h : InitialSeedSlots P J x₀) : OnlyInitialSeeds P (WindowFamily.seeded F J B x₀) := by
  intro z j hj
  by_cases hJ : j ∈ J
  · exact (h j hJ).1
  · simp [WindowFamily.seeded,hJ] at hj

/-- A continuous stage-zero scalar block contributes no bad probability near the reference seed. -/
lemma uniformSeedRate_initial {d : ℕ} {B : Set (Row L)} {x₀ : Row L} {g : Row L → Row d}
    (hg : ContinuousAt g x₀) {ε : ℝ} (hε : 0 < ε) :
    UniformSeedRate F B x₀ (fun z => if ε ≤ ‖g z.2 - g x₀‖ then 1 else 0) := by
  apply Rate.FilterRate.of_eventually
  have ht : Tendsto (fun z : PosProfile C × Row L => g z.2) (F ×ˢ 𝓝[B] x₀) (𝓝 (g x₀)) :=
    hg.tendsto.comp (tendsto_snd.mono_right nhdsWithin_le_nhds)
  filter_upwards [Metric.tendsto_nhds.1 ht ε hε] with z hz
  exact ite_eq_right (not_le.mpr (by simpa only [dist_eq_norm] using hz))

/-- Substituting a convergent deterministic schedule preserves every order. -/
lemma uniformSeedRate_schedule {B : Set (Row L)} {x₀ : Row L} {b : PosProfile C × Row L → ℝ≥0∞}
    (h : UniformSeedRate F B x₀ b) {x : PosProfile C → Row L}
    (hB : ∀ᶠ n in F, x n ∈ B) (hx : Tendsto x F (𝓝 x₀)) :
    Rate F (fun n => b (n,x n)) := by
  intro s
  obtain ⟨A,hA,h⟩ := h s
  exact ⟨A,hA,(tendsto_id.prodMk (tendsto_nhdsWithin_iff.2 ⟨hx,hB⟩)).eventually h⟩

/-- The unit closed ball is a compact choice for every convergent seed schedule. -/
lemma uniformSeedRate_schedule_closedBall {x₀ : Row L} {b : PosProfile C × Row L → ℝ≥0∞}
    (h : UniformSeedRate F (Metric.closedBall x₀ 1) x₀ b) {x : PosProfile C → Row L}
    (hx : ∀ ε > (0 : ℝ), ∀ᶠ n in F, ‖x n - x₀‖ < ε) :
    Rate F (fun n => b (n,x n)) := by
  apply uniformSeedRate_schedule h
  · filter_upwards [hx 1 one_pos] with n hn
    exact Metric.mem_closedBall.2 (by simpa only [dist_eq_norm] using hn.le)
  · apply Metric.tendsto_nhds.2
    intro ε hε
    simpa only [dist_eq_norm] using hx ε hε

/-- Family terminal tails use the same frozen mean and scalar centre as the prefix invariant. -/
def UniformWindowTails (P : Program C M L) (v : Convention) (p : Scales)
    (F : Filter (PosProfile C)) (q : StagePolicy L) (J : Finset (Fin L)) (B : Set (Row L))
    (x₀ : Row L) (K : ℕ) (c : C) (f : Row K × Row L → ℝ) : Prop :=
  let D := WindowFamily.seeded F J B x₀
  ∀ ε > (0 : ℝ), UniformSeedRate F B x₀ (fun z =>
    let G (W : Draw M z.1) := familyRun (P := P) (v := v) D z K W
    let t (W : Draw M z.1) := P.scalarsWith z.1 (D.seed z) (G W)
    matsLaw M (Width z.1) {W |
      (match q with
        | .restricted => familyRankRows (P := P) (v := v) (p := p) D z (G W)
        | .hybrid _ _ => True) ∧
      (ε ≤ |winAvg (z.1.1 c) (fun i => f (P.mask c (G W i), t W)) - P.realLimit p c f| ∨
      ε ≤ ‖t W - (P.pop p K).θ‖)})

end TensorEngine.BorelFeedback.VarDim
