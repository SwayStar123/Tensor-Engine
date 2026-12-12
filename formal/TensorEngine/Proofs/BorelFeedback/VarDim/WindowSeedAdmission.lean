import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedData
import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra
import TensorEngine.Proofs.BorelFeedback.VarDim.LiftedWindowTests
import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Each seed is already a test of its own window, even when the input and output classes differ. -/
lemma seed_class_mask (t : C × (Row k × Row L → ℝ)) (ht : t ∈ SeedTests P p k) :
    P.classTest t.1 t.2 = t.2 := by
  let X := P.keep p k (cls P.mat P.tr k)
  let U := P.keep p k (oppClass P.mat P.tr k)
  let x (a : ℕ) (u : Row k × Row L) :=
    if h : a ≤ k then p.σ a * P.gate a (GenX.restrRow h u.1) u.2 else 0
  have hX (a : ℕ) (ha : a ∈ insert k X) : P.inputClass a = P.inputClass k := by
    rcases Finset.mem_insert.1 ha with rfl | h
    · rfl
    · obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 (mem_retained_iff.1 h).2.1
      simp [Program.inputClass,hm,ht]
  have hU (a : ℕ) (ha : a ∈ U) :
      P.inputClass a = P.outputClass k ∧ P.outputClass a = P.inputClass k := by
    obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 (mem_retained_iff.1 ha).2.1
    cases h₁ : P.tr a <;> cases h₂ : P.tr k <;>
      simp_all [Program.inputClass,Program.outputClass]
  have hx (a : ℕ) (c : C) (hc : P.inputClass a = c) (u : Row k × Row L) :
      x a (P.mask c u.1,u.2) = x a u := by
    unfold x
    split_ifs with ha
    · unfold Program.gate
      apply congrArg (fun u' => p.σ a * P.toProgram.input a u' u.2)
      funext j
      by_cases hj : P.outputClass j = c <;> simp [Program.mask,GenX.restrRow,hc,hj]
    · rfl
  have heg (a : ℕ) (c : C) (hc : P.outputClass a = c) (u : Row k) :
      eg (P.mask c u) a = eg u a := by
    unfold eg
    split_ifs
    · simp [Program.mask,hc]
    · rfl
  obtain ⟨c,g⟩ := t
  change (c = P.inputClass k ∧
    ((∃ a ∈ insert k X, ∃ b ∈ insert k X, g = fun u => x a u * x b u) ∨
      (∃ a ∈ U, ∃ b ∈ insert k X, g = fun u => eg u.1 a * x b u))) ∨
    (c = P.outputClass k ∧
      ((∃ a ∈ U, ∃ b ∈ U, g = fun u => x a u * x b u) ∨
        g = fun u => (∑ a ∈ U, x a u ^ 2)^2)) at ht
  funext u
  change g (P.mask c u.1,u.2) = g u
  rcases ht with ⟨rfl,H|H⟩ | ⟨rfl,H|H⟩
  · obtain ⟨a,ha,b,hb,rfl⟩ := H
    exact congrArg₂ (· * ·) (hx a _ (hX a ha) u) (hx b _ (hX b hb) u)
  · obtain ⟨a,ha,b,hb,rfl⟩ := H
    exact congrArg₂ (· * ·) (heg a _ (hU a ha).2 u.1) (hx b _ (hX b hb) u)
  · obtain ⟨a,ha,b,hb,rfl⟩ := H
    exact congrArg₂ (· * ·) (hx a _ (hU a ha).1 u) (hx b _ (hU b hb).1 u)
  · subst g
    apply congrArg (fun y : ℝ => y^2)
    exact Finset.sum_congr rfl fun a ha => by rw [hx a _ (hU a ha).1 u]

/-- Oscillation after class reconstruction retains the shared polynomial envelope algebra. -/
lemma programOsc_algebra {dead : Set ℕ} {b : Coefficients L}
    (hm : PolyMoments (P.reducedLaw p k)) : ObservableAlgebra (P.osc p dead b (k := k)) := by
  constructor
  · intro a
    exact ⟨measurable_const,oscillation_const _ a⟩
  · intro g h hg hh
    refine ⟨fun a b => ⟨(hg.1.const_mul a).add (hh.1.const_mul b),?_⟩,⟨hg.1.mul hh.1,?_⟩⟩
    · exact oscillation_linear hg.2 hh.2 a b
    · exact oscillation_product hm hg.2 hh.2

/-- Reading a positive coordinate after reconstruction ignores the dead slots and the scalars. -/
lemma positive_eg_osc {dead : Set ℕ} {b : Coefficients L} {j : Fin k}
    (hj : j ∈ P.pos p k) : P.osc p dead b (fun x : Row k × Row L => eg x.1 j) := by
  let a := Fintype.equivFin ↑(P.pos p k) ⟨j,hj⟩
  let g (x : (Row (Fintype.card ↑(P.pos p k)) × Row (Fintype.card ↑(P.deadAt p dead k))) × Row L) :=
    x.1.1 a
  refine ⟨(measurable_eg k j).comp measurable_fst,?_⟩
  have hG : ∀ x : (Row (Fintype.card ↑(P.pos p k)) × Row (Fintype.card ↑(P.deadAt p dead k))) × Row L, eg (P.embed p dead b k x.2 x.1.1 x.1.2) j = g x := by
    intro x
    change eg (P.embed p dead b k x.2 x.1.1 x.1.2) j = _
    simp [eg,j.isLt,Program.embed,hj,picked,g,a]
  rw [show (fun x => eg (P.embed p dead b k x.2 x.1.1 x.1.2) j) = g from funext hG]
  refine ⟨1,1,1,∅,fun _ _ => 0,⟨?_,zeroEnvelope _ one_pos,MeasurableSet.empty,measure_empty,?_,?_⟩⟩
  · exact (measurable_pi_apply a).comp (measurable_fst.comp measurable_fst)
  · intro u v t _
    change |u a| ≤ _
    have hu := norm_le_pi_norm u a
    rw [Real.norm_eq_abs] at hu
    simp only [pow_one,one_mul]
    linarith [norm_nonneg v]
  · intro r hr ht u hu v t hv h₀
    simp [g]

/-- Seed windows are polynomially admitted after lifting earlier gates to the current prefix. -/
lemma active_seed_admitted (h : Valid P p q K) (hk : k < K) :
    ∀ t ∈ SeedTests P p k, Admitted P p q (P.classTest t.1 t.2) := by
  intro t ht
  rw [seed_class_mask t ht]
  let X := P.keep p k (cls P.mat P.tr k)
  let U := P.keep p k (oppClass P.mat P.tr k)
  let x (a : ℕ) (u : Row k × Row L) :=
    if h : a ≤ k then p.σ a * P.gate a (GenX.restrRow h u.1) u.2 else 0
  have hμ := valid_reduced_moments h hk.le
  have hAlg : ObservableAlgebra (Admitted P p q (k := k)) := by
    cases q with
    | restricted => exact programOsc_algebra (dead := Set.univ) (b := fun j _ => P.coef p j) hμ
    | hybrid dead b => exact programOsc_algebra (dead := dead) (b := b) hμ
  have hx (a : ℕ) : Admitted P p q (x a) := by
    have h0 := hAlg.1 0
    have hl := (hAlg.2 (gateAt P a (k := k)) (fun _ => 0) (lifted_window_gate_admitted h hk a) h0).1
      (p.σ a) 0
    have he : (fun u : Row k × Row L => p.σ a * gateAt P a u + 0*0) = x a := by
      funext u
      unfold gateAt x
      split_ifs <;> simp
    rwa [he] at hl
  have hEg (a : ℕ) (ha : a ∈ U) : Admitted P p q (fun t : Row k × Row L => eg t.1 a) := by
    have hp₁ := (mem_keep_iff_positive_of_memLp (valid_jointBorel h)
      (fun j hj => valid_population_inp_memLp h hj) hk).1 ha
    let i : Fin k := ⟨a,hp₁.1⟩
    have hi : i ∈ P.pos p k := by simp [Program.pos,i,hp₁.2.2]
    change Admitted P p q (fun t : Row k × Row L => eg t.1 i)
    cases q with
    | restricted => exact positive_eg_osc hi
    | hybrid dead b => exact positive_eg_osc hi
  have hProd {g f : Row k × Row L → ℝ} (hg : Admitted P p q g) (hf : Admitted P p q f) :
      Admitted P p q (fun t => g t*f t) := (hAlg.2 g f hg hf).2
  have hSq {g : Row k × Row L → ℝ} (hg : Admitted P p q g) :
      Admitted P p q (fun t => g t ^ 2) := by
    simpa only [pow_two] using hProd hg hg
  have hSum (J : Finset ℕ) {g : ℕ → Row k × Row L → ℝ}
      (h : ∀ j ∈ J, Admitted P p q (g j)) : Admitted P p q (fun t => ∑ j ∈ J, g j t) := by
    classical
    induction J using Finset.induction_on with
    | empty => simpa only [Finset.sum_empty] using hAlg.1 0
    | @insert j J hj ih =>
      have h0 := (hAlg.2 _ _ (h j (Finset.mem_insert_self j J))
        (ih fun i hi => h i (Finset.mem_insert_of_mem hi))).1 1 1
      simpa only [Finset.sum_insert hj,one_mul] using h0
  obtain ⟨c,g⟩ := t
  change (c = P.inputClass k ∧
    ((∃ a ∈ insert k X, ∃ b ∈ insert k X, g = fun u => x a u * x b u) ∨
      (∃ a ∈ U, ∃ b ∈ insert k X, g = fun u => eg u.1 a * x b u))) ∨
    (c = P.outputClass k ∧
      ((∃ a ∈ U, ∃ b ∈ U, g = fun u => x a u * x b u) ∨
        g = fun u => (∑ a ∈ U, x a u ^ 2)^2)) at ht
  rcases ht with ⟨_,H|H⟩ | ⟨_,H|H⟩
  · obtain ⟨a,ha,b,hb,rfl⟩ := H
    exact hProd (hx a) (hx b)
  · obtain ⟨a,ha,b,hb,rfl⟩ := H
    exact hProd (hEg a ha) (hx b)
  · obtain ⟨a,ha,b,hb,rfl⟩ := H
    exact hProd (hx a) (hx b)
  · subst g
    exact hSq (hSum U (g := fun j t => x j t ^ 2) (fun j _ => hSq (hx j)))

end TensorEngine.BorelFeedback.VarDim
