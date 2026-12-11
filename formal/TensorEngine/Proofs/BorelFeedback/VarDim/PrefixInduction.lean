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

/-- The shared prefix induction, uniform for nearby stage-zero seeds against one frozen population. -/
lemma active_prefix_induction_uniform {J : Finset (Fin L)} {B : Set (Row L)} {x₀ : Row L}
    (hB : IsCompact B) (hx₀ : x₀ ∈ B) (hseed : InitialSeedSlots P J x₀)
    (h : Valid P p q K) (hl : ActiveLimits P v p F K) :
    ∀ k ≤ K, FamilyInvariant (D := WindowFamily.seeded F J B x₀) (P := P) (v := v) (p := p)
      (fun _ => PolyBounded) q k := by
  sorry

/-- Uniform bounds are downward closed without shrinking their seed neighbourhoods. -/
lemma uniformSeedRate_mono {B : Set (Row L)} {x₀ : Row L} {a b : PosProfile C × Row L → ℝ≥0∞}
    (hab : ∀ z, a z ≤ b z) (hb : UniformSeedRate F B x₀ b) : UniformSeedRate F B x₀ a := by
  intro s
  obtain ⟨r,hr,A,hA,ht⟩ := hb s
  exact ⟨r,hr,A,hA,ht.mono fun n hn x hx hxR => (hab (n,x)).trans (hn x hx hxR)⟩

/-- Adding two uniform rates takes a common smaller radius and adds their finite constants. -/
lemma uniformSeedRate_add {B : Set (Row L)} {x₀ : Row L} {a b : PosProfile C × Row L → ℝ≥0∞}
    (ha : UniformSeedRate F B x₀ a) (hb : UniformSeedRate F B x₀ b) :
    UniformSeedRate F B x₀ (fun z => a z + b z) := by
  intro s
  obtain ⟨r,hr,A,hA,h⟩ := ha s
  obtain ⟨r',hr',A',hA',h'⟩ := hb s
  refine ⟨min r r',lt_min hr hr',A+A',ENNReal.add_ne_top.2 ⟨hA,hA'⟩,?_⟩
  filter_upwards [h,h'] with n hn hn' x hx hR
  rw [ENNReal.add_div]
  exact add_le_add (hn x hx (hR.trans (min_le_left _ _))) (hn' x hx (hR.trans (min_le_right _ _)))

/-- A continuous stage-zero scalar block contributes no bad probability near the reference seed. -/
lemma uniformSeedRate_initial {d : ℕ} {B : Set (Row L)} {x₀ : Row L} {g : Row L → Row d}
    (hg : ContinuousAt g x₀) {ε : ℝ} (hε : 0 < ε) :
    UniformSeedRate F B x₀ (fun z => if ε ≤ ‖g z.2 - g x₀‖ then 1 else 0) := by
  obtain ⟨r,hr,hn⟩ := Metric.continuousAt_iff.1 hg ε hε
  intro s
  refine ⟨r/2,half_pos hr,0,ENNReal.zero_ne_top,Filter.Eventually.of_forall fun n x _ hx => ?_⟩
  have hdist : dist x x₀ < r := by
    rw [dist_eq_norm]
    exact hx.trans_lt (half_lt_self hr)
  have he : ‖g x - g x₀‖ < ε := by simpa only [dist_eq_norm] using hn hdist
  exact (if_neg he.not_ge).trans_le bot_le

/-- Evaluate a uniform rate at the reference seed, keeping its common rate constant. -/
lemma uniformSeedRate_reference {B : Set (Row L)} {x₀ : Row L} {b : PosProfile C × Row L → ℝ≥0∞}
    (h : UniformSeedRate F B x₀ b) (hx₀ : x₀ ∈ B) : Rate F (fun n => b (n,x₀)) := by
  intro s
  obtain ⟨r,hr,A,hA,ht⟩ := h s
  exact ⟨A,hA,ht.mono fun n hn => hn x₀ hx₀ (by simpa using hr.le)⟩

/-- Substituting a convergent deterministic schedule into a uniform rate changes no exponent. -/
lemma uniformSeedRate_schedule {B : Set (Row L)} {x₀ : Row L} {b : PosProfile C × Row L → ℝ≥0∞}
    (h : UniformSeedRate F B x₀ b) {x : PosProfile C → Row L}
    (hB : ∀ᶠ n in F, x n ∈ B) (hx : Tendsto x F (𝓝 x₀)) :
    Rate F (fun n => b (n,x n)) := by
  intro s
  obtain ⟨r,hr,A,hA,h⟩ := h s
  refine ⟨A,hA,?_⟩
  have hnear : ∀ᶠ n in F, ‖x n - x₀‖ < r :=
    (Metric.tendsto_nhds.1 hx r hr).mono fun n hn => by simpa only [dist_eq_norm] using hn
  filter_upwards [h,hB,hnear] with n hn hnB hnR
  exact hn (x n) hnB hnR.le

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

/-- The compact-seed specification supports the same rate calculus as fixed widths. -/
lemma seeded_window_rate_algebra (J : Finset (Fin L)) (B : Set (Row L)) (x₀ : Row L) :
    WindowRateAlgebra (WindowFamily.seeded F J B x₀) :=
  ⟨fun h hu => uniformSeedRate_mono h hu, fun ha hb => uniformSeedRate_add ha hb,
    fun _ => ⟨1,one_pos,0,ENNReal.zero_ne_top,Filter.Eventually.of_forall fun _ _ _ _ => bot_le⟩⟩

end TensorEngine.BorelFeedback.VarDim
