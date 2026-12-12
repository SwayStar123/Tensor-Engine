import TensorEngine.Proofs.BorelFeedback.VarDim.ClassWindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.HybridWindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}
set_option maxHeartbeats 800000

variable {D : WindowFamily C L} {dead : Set ℕ} {b : Coefficients L}

lemma avg_crop {n r : ℕ} (hr : r ≤ n) (f : Fin n → ℝ) :
    avg (fun i : Fin r => f (Fin.castLE hr i)) = winAvg r f := by
  unfold avg
  rw [winAvg_self,winAvg_eq hr]

/-- The deterministic sample seen by an active output window; ignored padding is
    absent from both the empirical moments and the exceptional-set union. -/
def terminalSample (D : WindowFamily C L) (c : C) :
    Sample D.Index (Fintype.card ↑(classPos P p k c)) L where
  Ω z := Fin (Width (D.profile z)) → Row k
  measurableSpace _ := inferInstance
  P z := Limits.weightLaw (Width (D.profile z)) k
  size z := (D.profile z).1 c
  row z i E :=
    pick (classPos P p k c) (familyResampled (P := P) (v := v) D z E
      (Fin.castLE (le_outerWidth (D.profile z).1 c) i))
  param z E :=
    P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E)

def terminalFree (D : WindowFamily C L) (c : C) (dead : Set ℕ) :
    ∀ z, Fin ((terminalSample (P := P) (p := p) (v := v) (k := k) D c).size z) →
      (terminalSample (P := P) (p := p) (v := v) (k := k) D c).Ω z →
        Row (Fintype.card ↑(classDead P p dead k c)) :=
  fun z i E => pick (classDead P p dead k c) (familyResampled (P := P) (v := v) D z E
    (Fin.castLE (le_outerWidth (D.profile z).1 c) i))

lemma terminal_transfer_ready {T : (j : ℕ) → (Row j → ℝ) → Prop} (S : WindowSupportFor (D := D) P v p q k)
    (hs : FamilyReducedRates (D := D) P v p T q k) (c : C) :
    FamilyTransferReady (D₀ := D) (T _) (terminalSample (P := P) (p := p) (v := v) D c)
      (classPosLaw P p k c) (P.pop p k).θ (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k) S.good := by
  refine ⟨S.rare,?_,?_⟩
  · intro z N hNm hN i
    exact S.ac z c N hNm hN ⟨Fin.castLE (le_outerWidth _ _) i,i.isLt⟩
  · intro g hg hgp ε hε
    have he (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
      avg_crop (le_outerWidth (D.profile z).1 c) (fun i =>
        g (pick (classPos P p k c) (familyResampled (P := P) (v := v) D z E i)))
    simp only [terminalSample, he]
    exact hs c g hg hgp ε hε

end TensorEngine.BorelFeedback.VarDim
