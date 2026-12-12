import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveRowRates
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveWindowBias
import TensorEngine.Proofs.BorelFeedback.VarDim.ConditionalWindowKernel
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowMagnitude
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveEventGeometry
import TensorEngine.Proofs.Programs.Measurable.CondFluct
import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassAppend

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L} {D : WindowFamily C L}

def WindowMoments (T : FamilyPositiveWindow D P v p q k)
    (g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ) (s : ℕ) : Prop :=
    ∃ H : ℝ, ∃ B : ∀ n : D.Index, Set (Fin (Width (D.profile n)) → Row k),
      (∀ n, MeasurableSet (B n) ∧ B n ⊆ T.event n) ∧ familyResRate D (fun n => T.event n \ B n) ∧
      ∀ n E, E ∈ B n →
        (∀ i, MemLp (windowConditionalTest (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E i)
          (4*s+4 : ℕ) (gaussianReal 0 1)) ∧
        winAvg ((D.profile n).1 (P.outputClass k)) (fun i => ∫ z,
          |windowConditionalTest (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E i z| ^ (4*s+4)
          ∂gaussianReal 0 1) ≤ H

def WindowBias (T : FamilyPositiveWindow D P v p q k)
    (g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ) : Prop :=
    ∀ ε > (0 : ℝ), familyResRate D fun n => T.event n ∩ {E |
      ε ≤ |windowConditionalMean (D := D) (P := P) (p := p) (v := v) (P.outputClass k) g n E -
          ∫ u, g u ∂classPosLaw P p (k+1) (P.outputClass k)|}

/-- The conditional fluctuation calculation only consumes a moment bound and a bias bound. -/
lemma positive_window_reduced_output (hD : WindowRateAlgebra D)
    (hClose : WindowOrderClosure D) (hBorel : P.jointBorel K) (hk : k < K)
    (T : FamilyPositiveWindow D P v p q k)
    (g : Row (Fintype.card ↑(classPos P p (k+1) (P.outputClass k))) → ℝ)
    (hm : Measurable g) (hMom : ∀ s, WindowMoments T g s) (hBias : WindowBias T g)
    (ε : ℝ) (hε : 0 < ε) :
    familyResRate D fun n => familyRestrict (P := P) (v := v) (p := p) D q n (k+1) ∩
      {E | ε ≤ |winAvg ((D.profile n).1 (P.outputClass k)) (fun i =>
        g (pick (classPos P p (k+1) (P.outputClass k)) (familyResampled (P := P) (v := v) D n E i))) -
        ∫ u, g u ∂classPosLaw P p (k+1) (P.outputClass k)|} := by
  apply hClose
  intro s
  let c := P.outputClass k
  let stat (n : D.Index) (E : Fin (Width (D.profile n)) → Row (k+1)) :=
    winAvg ((D.profile n).1 c) fun i => g (pick (classPos P p (k+1) c) (familyResampled (P := P) (v := v) D n E i))
  let K' (n : D.Index) (E : Fin (Width (D.profile n)) → Row k) :=
    windowConditionalMean (D := D) (P := P) (p := p) (v := v) c g n E
  let mean := ∫ u, g u ∂classPosLaw P p (k+1) c
  have hhalf := half_pos hε
  obtain ⟨H,B,hB,hTB,hM⟩ := hMom s
  let E₀ (n : D.Index) : Set (Fin (Width (D.profile n)) → Row (k+1)) := initCol ⁻¹' (familyRestrict (P := P) (v := v) (p := p) D q n k \ T.event n)
  let E₁ (n : D.Index) : Set (Fin (Width (D.profile n)) → Row (k+1)) := initCol ⁻¹' (T.event n \ B n)
  let E₂ (n : D.Index) : Set (Fin (Width (D.profile n)) → Row (k+1)) := initCol ⁻¹' (T.event n ∩ {E | ε/2 ≤ |K' n E - mean|})
  let E₃ (n : D.Index) : Set (Fin (Width (D.profile n)) → Row (k+1)) := initCol ⁻¹' B n ∩
    {E | ε/2 ≤ |stat n E - K' n (initCol E)|}
  have h₀ := family_resRate_init hD T.rare
  have h₁ := family_resRate_init hD hTB
  have h₂ := family_resRate_init hD (hBias (ε/2) hhalf)
  let A₃ := ENNReal.ofReal (concG s H (ε/2))
  refine ⟨fun n => Limits.weightLaw (Width (D.profile n)) (k+1) ((E₀ n ∪ E₁ n) ∪ E₂ n),
    family_resRate_union hD (family_resRate_union hD h₀ h₁) h₂,A₃,ENNReal.ofReal_ne_top,?_⟩
  intro n
  have L₃n := positive_window_fluctuation_bound hBorel hk T n (B n)
    (hB n).1 (hB n).2 g hm s (ε/2) hhalf H (hM n)
  let μ := Limits.weightLaw (Width (D.profile n)) (k+1)
  change μ (familyRestrict (P := P) (v := v) (p := p) D q n (k+1) ∩ {E | ε ≤ |stat n E - mean|}) ≤ _
  have hsub : familyRestrict (P := P) (v := v) (p := p) D q n (k+1) ∩ {E | ε ≤ |stat n E - mean|} ⊆
      ((E₀ n ∪ E₁ n) ∪ E₂ n) ∪ E₃ n := by
    rintro E ⟨hE,he⟩
    by_contra H'
    have hT : initCol E ∈ T.event n := by
      by_contra hn
      exact H' (Or.inl (Or.inl (Or.inl ⟨family_restrict_init D n hE,hn⟩)))
    have hB' : initCol E ∈ B n := by
      by_contra hn
      exact H' (Or.inl (Or.inl (Or.inr ⟨hT,hn⟩)))
    have h1 : |K' n (initCol E) - mean| < ε/2 :=
      lt_of_not_ge fun hn => H' (Or.inl (Or.inr ⟨hT,hn⟩))
    have h2 : |stat n E - K' n (initCol E)| < ε/2 :=
      lt_of_not_ge fun hn => H' (Or.inr ⟨hB',hn⟩)
    have he' : ε ≤ |stat n E - mean| := he
    linarith [abs_sub_le (stat n E) (K' n (initCol E)) mean]
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add le_rfl L₃n))

/-- Combine conditional concentration in the output class with inherited rates in every other class. -/
lemma positive_window_reduced (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (hClose : WindowOrderClosure D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k) (hb : FamilySeedRates P v p D q k)
    (T : FamilyPositiveWindow D P v p q k) : FamilyReducedRates (D := D) P v p (fun _ => PolyBounded) q (k+1) := by
  intro c g hm hg ε hε
  by_cases hc : P.outputClass k = c
  · subst c
    exact positive_window_reduced_output hD hClose (valid_jointBorel h) hk T g hm
      (positive_window_moments hD hLift h hl hk hp hs hb T hm hg)
      (positive_window_bias hD hLift h hl hk hp hs hb T hm hg) ε hε
  · exact family_reducedRates_no_new_class hD (fun A hg hA => hg.comp A hA) (valid_jointBorel h) hk hs.2.1 c
      (fun h => hc h.2) g hm hg ε hε

end TensorEngine.BorelFeedback.VarDim
