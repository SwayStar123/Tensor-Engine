import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeeds
import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarRates

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- In a scalar-block transfer, only the previously computed instructions retain their empirical values. -/
def scalarBefore (j : Fin L) (t θ : Row L) : Row L :=
  fun i => if i < j then t i else θ i

lemma prior_scalarBefore (j : Fin L) (t θ : Row L) : prior j (scalarBefore j t θ) = prior j t := by
  funext i
  exact if_pos (show Fin.castLT i (i.isLt.trans j.isLt) < j from i.isLt)

lemma norm_scalarBefore_sub_lt (j : Fin L) (t θ : Row L) {δ : ℝ} (hδ : 0 < δ)
    (h : ∀ i < j, |t i - θ i| < δ) : ‖scalarBefore j t θ - θ‖ < δ := by
  apply (pi_norm_lt_iff hδ).2
  intro i
  by_cases hi : i < j
  · simpa only [scalarBefore,Pi.sub_apply,Real.norm_eq_abs,hi,if_true] using h i hi
  · simpa only [scalarBefore,Pi.sub_apply,hi,if_false,sub_self,norm_zero] using hδ

/-- A row already executed before a block is not changed by freezing that block's unread scalar suffix. -/
lemma embed_scalarBefore {dead : Set ℕ} {b : Coefficients L} (hb : P.toProgram.Causal b K)
    (hk : k ≤ K) (j : Fin L) (hj : P.time j = k) (t θ : Row L)
    (u : Row (Fintype.card ↑(P.pos p k))) (z : Row (Fintype.card ↑(P.deadAt p dead k))) :
    P.embed p dead b k (scalarBefore j t θ) u z = P.embed p dead b k t u z := by
  funext a
  have he := hb a.val (a.isLt.trans_le hk) (scalarBefore j t θ) t (by
    intro i hi
    have hi' : i < j := by
      by_contra! H
      have H' := (P.ordered H).trans hi
      rw [hj] at H'
      exact (not_le_of_gt a.isLt) H'
    simp [scalarBefore,hi'])
  simp only [Program.embed,he]

/-- A growth-independent specification for the new moments at one stage. -/
def MomentTransfers (P : Program C M L) (v : Convention) (p : Scales) (q : StagePolicy L)
    (D : WindowFamily C L) (k : ℕ) : Prop :=
  ∀ (j : Fin L) (hj : P.time j = k+1) (ψ : Row (P.time j) × Row j.val → ℝ),
    P.scalar j = .moment ψ →
    FamilyLocalRows (P := P) (p := p) (v := v) D q (P.momentClass j)
      (fun t => scalarBefore j t (P.pop p (k+1)).θ)
      (fun x : Row (k+1) × Row L => ψ (GenX.restrRow hj.le x.1,prior j x.2))

/-- A new moment needs the row transfer only with its own earlier scalar slots fixed to tolerance. -/
lemma family_new_moment_rate {D : WindowFamily C L} (hD : WindowRateAlgebra D) (hD₀ : OnlyInitialSeeds P D)
    (hx : MomentTransfers P v p q D k) :
    ∀ j : Fin L, P.time j = k+1 → ∀ ψ : Row (P.time j) × Row j.val → ℝ, P.scalar j = .moment ψ →
      ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), familyResRate D (fun z =>
      familyRestrict (P := P) (p := p) (v := v) D q z (k+1) ∩
        {E | let t := P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E)
             let θ := (P.pop p (k+1)).θ
             ε ≤ |t j - θ j| ∧ ∀ i < j, |t i - θ i| < δ}) := by
  intro j hj ψ hψ ε hε
  let θ := (P.pop p (k+1)).θ
  let c := P.momentClass j
  let f (x : Row (k+1) × Row L) := ψ (GenX.restrRow hj.le x.1, prior j x.2)
  let Q := fun t => scalarBefore j t θ
  obtain ⟨δ,hδ,hR⟩ := hx j hj ψ hψ ε hε
  refine ⟨δ,hδ,hD.mono ?_ hR⟩
  intro z
  apply measure_mono
  rintro E ⟨hER,hE,hPrior⟩
  let n := D.profile z
  let G := familyResampled (P := P) (v := v) D z E
  let t := P.scalarsWith n (D.seed z) G
  have hseed : D.seed z j = none := by
    cases hsj : D.seed z j with
    | none => rfl
    | some a =>
      have hn := hD₀ z j (by simp [hsj])
      omega
  have hEmp : t j = winAvg (n.1 c) (fun i => f (P.mask c (G i),Q t)) := by
    dsimp only [t]
    rw [windowScalars_instruction n (D.seed z) G j hj.le,hseed,hψ]
    simp only [f,Q,prior_scalarBefore,c]
  have hPop : θ j = P.realLimit p c f := by
    dsimp only [θ]
    rw [windowPopulation_instruction p j hj,hψ]
    rfl
  refine ⟨hER,(norm_scalarBefore_sub_lt j t θ hδ hPrior).le,?_⟩
  change ε ≤ |t j - θ j| at hE
  rwa [hEmp,hPop] at hE

/-- One scalar instruction, after its earlier scalar reads have stabilized. -/
lemma family_scalar_instruction_rate {D : WindowFamily C L} (hD : WindowRateAlgebra D) (hD₀ : OnlyInitialSeeds P D)
    (hSReg : P.scalarRegular p K) (hs : FamilyScalarRates (D := D) P v p q k)
    (hx : MomentTransfers P v p q D k) :
    ∀ j : Fin L, ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), familyResRate D (fun z =>
      familyRestrict (P := P) (p := p) (v := v) D q z (k+1) ∩
        {E | let t := P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E)
             let θ := (P.pop p (k+1)).θ
             ε ≤ |t j - θ j| ∧ ∀ i < j, |t i - θ i| < δ}) := by
  intro j ε hε
  let t (z : D.Index) (E : Fin (Width (D.profile z)) → Row (k+1)) :=
    P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E)
  let θ := (P.pop p (k+1)).θ
  by_cases hOld : P.time j ≤ k
  · refine ⟨1,one_pos, hD.mono ?_ (hs ε hε)⟩
    intro z
    let n := D.profile z
    let S₀ := familyRestrict (P := P) (p := p) (v := v) D q z k ∩
      {E | ε ≤ ‖P.scalarsWith n (D.seed z) (familyResampled (P := P) (v := v) D z E) -
        (P.pop p k).θ‖}
    have hM := Measure.le_map_apply (μ := Limits.weightLaw (Width n) (k+1))
      (measurable_initCol (Width n) k).aemeasurable S₀
    rw [weightLaw_map_initCol] at hM
    refine (measure_mono ?_).trans hM
    rintro E ⟨hE,hj,_⟩
    refine ⟨family_restrict_init D z hE,?_⟩
    have he : P.scalarsWith n (D.seed z)
        (familyResampled (P := P) (v := v) D z (initCol E)) j = t z E j := by
      rw [← family_resampled_init]
      exact window_scalars_prefix n (D.seed z) (Nat.le_succ k) _ j hOld
    change ε ≤ |t z E j - θ j| at hj
    rw [← he, show θ j = (P.pop p k).θ j from windowPopulation_earlier_slot p j hOld] at hj
    apply hj.trans
    simpa only [Pi.sub_apply,Real.norm_eq_abs] using norm_le_pi_norm (P.scalarsWith n (D.seed z) (familyResampled (P := P) (v := v) D z (initCol E)) -
        (P.pop p k).θ) j
  by_cases hFuture : k+1 < P.time j
  · refine ⟨1,one_pos, hD.mono ?_ hD.zero⟩
    intro z
    apply le_of_eq
    apply measure_mono_null _ measure_empty
    rintro E ⟨_,hj,_⟩
    change ε ≤ |t z E j - θ j| at hj
    rw [show t z E j = 0 from windowScalars_future_zero _ _ _ j hFuture,
      show θ j = 0 from windowPopulation_future_zero p j hFuture, sub_self,abs_zero] at hj
    exact (not_le_of_gt hε hj).elim
  have htime : P.time j = k+1 := by omega
  have hzero (z : D.Index) : D.seed z j = none := by
    cases hseed : D.seed z j with
    | none => rfl
    | some a =>
      have hbad := hD₀ z j (by simp [hseed])
      omega
  have hreg := hSReg.2 j
  generalize hP : P.scalar j = op at hreg ⊢
  cases op with
  | moment ψ =>
    exact family_new_moment_rate hD hD₀ hx j htime ψ hP ε hε
  | map Φ =>
    have hΦ : ContinuousAt Φ (prior j (P.pop p (P.time j)).θ) := hreg.2
    rw [htime] at hΦ
    change ContinuousAt Φ (prior j θ) at hΦ
    obtain ⟨δ,hδ,hcont⟩ := Metric.continuousAt_iff.1 hΦ ε hε
    refine ⟨δ,hδ,hD.mono ?_ hD.zero⟩
    intro z
    apply le_of_eq
    apply measure_mono_null _ measure_empty
    rintro E ⟨_,hbad,hprior⟩
    have ht : t z E j = Φ (prior j (t z E)) := by
      dsimp only [t]
      rw [windowScalars_instruction _ _ _ j htime.le, hzero z, hP]
    have hθ : θ j = Φ (prior j θ) := by
      dsimp only [θ]
      rw [windowPopulation_instruction p j htime, hP]
    have hdist : dist (prior j (t z E)) (prior j θ) < δ := by
      rw [dist_eq_norm]
      apply (pi_norm_lt_iff hδ).2
      intro i
      exact hprior (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
    have hsmall := hcont hdist
    rw [dist_eq_norm,Real.norm_eq_abs,← ht,← hθ] at hsmall
    exact (not_lt_of_ge hbad hsmall).elim

/-- Propagate scalar moments after the next G-coordinate, using the common triangular rate calculus. -/
lemma scalar_block_of_transfers {D : WindowFamily C L} (hD : WindowRateAlgebra D) (hD₀ : OnlyInitialSeeds P D)
    (hSReg : P.scalarRegular p K) (hs : FamilyScalarRates (D := D) P v p q k)
    (hx : MomentTransfers P v p q D k) :
    FamilyScalarRates (D := D) (P := P) (v := v) (p := p) q (k+1) :=
  triangular_rate_of_step hD (fun z => Limits.weightLaw (Width (D.profile z)) (k+1))
    (fun z => familyRestrict (P := P) (p := p) (v := v) D q z (k+1))
    (fun z E => P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E))
    (P.pop p (k+1)).θ (family_scalar_instruction_rate hD hD₀ hSReg hs hx)

lemma family_scalar_block {D : WindowFamily C L} (hD : WindowRateAlgebra D) (hD₀ : OnlyInitialSeeds P D)
    (h : Valid P p q K) (hk : k < K)
    (hs : FamilyInvariant (D := D) (P := P) (v := v) (p := p) (fun _ => PolyBounded) q k)
    (S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q (k+1))
    (hr : ReconstructionFor (D := D) (P := P) (v := v) (p := p) q S)
    (ht : FamilyReducedRates (D := D) (P := P) (v := v) (p := p) (fun _ => PolyBounded) q (k+1)) :
    FamilyScalarRates (D := D) (P := P) (v := v) (p := p) q (k+1) := by
  have hSReg : P.scalarRegular p K := by
    cases q with
    | restricted => exact h.1
    | hybrid _ _ => exact h.1.scalar
  apply scalar_block_of_transfers hD hD₀ hSReg hs.2.2
  intro j hj ψ hψ
  let θ := (P.pop p (k+1)).θ
  let c := P.momentClass j
  let f (x : Row (k+1) × Row L) := ψ (GenX.restrRow hj.le x.1, prior j x.2)
  let Q := fun t => scalarBefore j t θ
  have hAdmit : Admitted P p q (P.classTest c f) := by
    have hh : P.integrands (fun d => Admitted P p q (k := d)) K := by
      cases q with
      | restricted => exact h.2
      | hybrid _ _ => exact h.2
    have hj' := hh.2 j
    rw [hψ] at hj'
    have hf (d : ℕ) (hjd : P.time j = d) :
        Admitted P p q (P.classTest c (fun x : Row d × Row L => ψ (GenX.restrRow hjd.le x.1, prior j x.2))) := by
      subst d
      exact hj'
    exact hf (k+1) hj
  have hQ : match q with
      | .restricted => True
      | .hybrid dead b => ∀ t u z, P.embed p dead b (k+1) (Q t) u z = P.embed p dead b (k+1) t u z := by
    cases q with
    | restricted => trivial
    | hybrid dead b => exact fun t u z => embed_scalarBefore h.1.causal hk j hj t θ u z
  exact family_window_transfer_local hD h hk S hr ht c hAdmit Q (by cases q <;> exact hQ)

/-- The fixed-program scalar block specializes the shared family calculation. -/
lemma active_scalar_block (h : Valid P p q K) (hk : k < K)
    (hs : Invariant P v p F q k) (S : WindowSupport P v p F q (k+1))
    (hr : Reconstruction P v p F q S) (ht : ReducedRates P v p F q (k+1)) :
    ScalarRates P v p F q (k+1) :=
  family_scalar_block fixed_window_rate_algebra (by
    intro z j hz
    simp [WindowFamily.fixed] at hz) h hk hs S hr ht

end TensorEngine.BorelFeedback.VarDim
