import TensorEngine.Proofs.BorelFeedback.VarDim.WindowClassBudget
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L)
variable {p : Scales} {c : C} {f : Row K × Row L → ℝ}

/-- Freeze each gate at its prefix's population scalars. -/
def Program.frozen (p : Scales) : Program C M 0 where
  mat := P.mat
  tr := P.tr
  time := Fin.elim0
  ordered := fun j => Fin.elim0 j
  scalar := fun j => Fin.elim0 j
  φ := fun k x => P.freeze p k x.1
  source := P.source
  target := P.target
  momentClass := Fin.elim0

/-- Rank-free hypotheses already supply finite-horizon Borel measurability. -/
lemma rankfree_jointBorel (h : RankFreeHyp P p K c f) : P.jointBorel K := by
  have hm (j : Fin L) : match P.scalar j with
      | .map _ => True
      | .moment ψ => Measurable (P.classTest (P.momentClass j) (momentTest j ψ)) := by
    have hh := h.2.2.1 j
    generalize he : P.scalar j = op at hh ⊢
    cases op with
    | map => trivial
    | moment ψ => exact hh.1
  have hreg (j : Fin L) : match P.scalar j with
      | .map Φ => Measurable Φ
      | .moment _ => True := by
    have hh := h.1.2 j
    generalize he : P.scalar j = op at hh ⊢
    cases op with
    | map Φ => exact hh.1
    | moment => trivial
  exact ⟨⟨fun k hk => (h.2.1 k hk).1,hm⟩,hreg⟩

lemma rankfree_frozen_growth (h : RankFreeHyp P p K c f) (hk : k < K) :
    PolyBounded (P.freeze p k) := by
  obtain ⟨_,r,hr,A,D,hD,hDeg,hR,_⟩ := h.2.1 k hk
  exact ⟨A,1,fun u => hR u (P.pop p k).θ (by simpa using hr.le)⟩

lemma frozen_gate_eq (j : ℕ) (u : Row j) :
    (P.frozen p).gate j u 0 = P.freeze p j u := by
  change P.gate j (P.mask (P.inputClass j) u) (P.pop p j).θ = P.gate j u (P.pop p j).θ
  unfold Program.gate
  rw [mask_idempotent]

lemma frozen_population_law (k : ℕ) : ((P.frozen p).pop p k).law = (P.pop p k).law := by
  have hF (j : ℕ) (hj : j < k) : P.freeze p j = (P.frozen p).freeze p j := by
    funext u
    have hθ : ((P.frozen p).pop p j).θ = 0 := Subsingleton.elim _ _
    change P.freeze p j u = (P.frozen p).gate j u ((P.frozen p).pop p j).θ
    rw [hθ,frozen_gate_eq P]
  exact (pop_law_of_frozen (P.frozen p) p (P.freeze p) hF).trans
    ((pop_law_of_frozen P p (P.freeze p) (fun _ _ => rfl)).symm)

lemma frozen_classLaw (k : ℕ) (c : C) : (P.frozen p).classLaw p k c = P.classLaw p k c := by
  unfold Program.classLaw
  rw [frozen_population_law]
  rfl

lemma rankfree_frozen_constant (h : RankFreeHyp P p K c f) (hSc : ClassScales P p) :
    ConstantHyp (P.frozen p) p K := by
  apply moment_free_constant (P.frozen p) p
  · intro j hj
    simp_rw [frozen_gate_eq]
    exact ((rankfree_jointBorel P h).1.1 j hj).comp
      ((measurable_id (α := Row j)).prodMk (measurable_const (a := (P.pop p j).θ)))
  · intro j hj
    simp_rw [frozen_gate_eq]
    exact rankfree_frozen_growth P h hj
  · exact hSc

lemma frozen_active_limits {v : Convention} {F : Filter (PosProfile C)}
    (h : ActiveLimits P v p F K) : ActiveLimits (P.frozen p) v p F K := by
  exact ⟨h.positive,h.sameScale,h.gram,h.cross⟩

end TensorEngine.BorelFeedback.VarDim
