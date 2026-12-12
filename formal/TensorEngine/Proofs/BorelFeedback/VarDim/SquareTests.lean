import TensorEngine.Proofs.BorelFeedback.ModeModel
import TensorEngine.Proofs.BorelFeedback.VarDim.EmpiricalPolyBudget
import TensorEngine.Proofs.BorelFeedback.VarDim.ExactWindowContinuity
import TensorEngine.Proofs.BorelFeedback.VarDim.ModeState
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareInstance

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward ProgramsModes

universe u

variable {M L K : ℕ} (P : BorelFeedback.Program M L)

lemma square_balanced : (squareInstance P).balanced 1 = unitScales := by
  simp [Program.balanced, unitScales, Pi.one_def]

/-- Packing changes the sum norm by at most two and hence preserves polynomial growth. -/
lemma square_global {f : Row K × Row L → ℝ} : GlobalPoly f ↔ BorelFeedback.GlobalPoly f := by
  constructor
  · intro h
    obtain ⟨A,_,d,hd⟩ := globalPoly_growth h
    exact ⟨A,d,hd⟩
  intro h
  obtain ⟨A,d,hd⟩ := h
  have hA : 0 ≤ A := by simpa using (abs_nonneg (f (0,0))).trans (hd 0 0)
  refine ⟨A * 2^d,d,fun x => ?_⟩
  let u : Row K := fun i => x (Fin.castAdd L i)
  let t : Row L := fun i => x (Fin.natAdd K i)
  have hnormU : ‖u‖ ≤ ‖x‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i => norm_le_pi_norm x (Fin.castAdd L i)
  have hnormT : ‖t‖ ≤ ‖x‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i => norm_le_pi_norm x (Fin.natAdd K i)
  calc
    _ ≤ A * (1+‖u‖+‖t‖)^d := hd u t
    _ ≤ A * (2*(1+‖x‖))^d :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hA
    _ = _ := by rw [mul_pow, mul_assoc]

lemma square_global_program (h : GlobalProgram P K) : (squareInstance P).globalPoly K := by
  refine ⟨(square_integrands P _).2 ⟨fun i hi => square_global.mpr (h.1.1 i hi),?_⟩,?_⟩
  · intro j
    have hh := h.1.2 j
    cases he : P.scalar j <;> rw [he] at hh
    · exact square_global.mpr hh
    · trivial
  · intro j
    have hh := h.2 j
    rw [square_scalar]
    cases he : P.scalar j <;> rw [he] at hh
    · trivial
    · obtain ⟨A,d,hd⟩ := hh
      exact ⟨A,d,hd⟩

lemma square_exact_hyp {b : Coefficients L} (h : BorelFeedback.HybridHyp P K ∅ b)
    {f : Row K × Row L → ℝ} (hm : Measurable f)
    (hf : H1 (P.reducedLaw K) (P.pop K).θ (P.comp b f)) :
    ExactHyp (squareInstance P) unitScales K () f := by
  let Q := squareInstance P
  have he {k : ℕ} {g : Row k × Row L → ℝ}
      (hg : Q.osc unitScales ∅ b g) : Q.compHyp unitScales b g := by
    have hz : ∀ u : Row (Fintype.card ↑(Q.deadAt unitScales ∅ k)), u = 0 := by
      intro u
      funext i
      have hi := ((Fintype.equivFin ↑(Q.deadAt unitScales ∅ k)).symm i).property
      simp [Program.deadAt, zeroSlots] at hi
    refine ⟨hg.1,?_⟩
    have h₁ := h1_surrogate hg.2
    simpa only [hz] using h₁
  obtain ⟨hc,hi⟩ := (square_hybrid P h.standing ∅ b).2 h
  refine ⟨b,hc,⟨fun k hk => he (hi.1 k hk),?_⟩,?_⟩
  · intro j
    have hh := hi.2 j
    cases hj : (squareInstance P).scalar j <;> rw [hj] at hh
    · exact he hh
    · trivial
  · rw [square_classTest]
    exact he ((square_deadOsc P ∅ b f).2 ⟨hm,(deadOsc_empty_iff P b f).2 hf⟩)

def sequence (j : ℕ) := squareProfile ⟨j+1,Nat.succ_pos j⟩

def sequenceWidth (j : ℕ) := ((j+1 : ℕ) : ℝ)

lemma sequence_ratio : RatioSchedule sequence sequenceWidth 1 := by
  have hp (j : ℕ) : 0 < sequenceWidth j := Nat.cast_pos.2 (Nat.succ_pos j)
  exact ⟨hp,fun _ => tendsto_const_nhds.congr fun j => (div_self (hp j).ne').symm⟩

lemma sequence_tendsto : Tendsto sequenceWidth atTop atTop :=
  tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)

lemma sequence_width (j : ℕ) : Width (sequence j) = j+1 := square_width _

/-- Push the one-class joint packet to the square augmented array on positive widths. -/
lemma square_exchangeable (hB : (squareInstance P).jointBorel K) :
    ClassExchangeable (squareInstance P) .source K ↔ AugmentedExchangeable P K := by
  constructor
  · intro hx
    have H (n : PosProfile Unit) : Blocks.Exchangeable ((matsLaw M (Width n)).map (P.augmented (Width n) K)) := by
      intro π
      let e : Fin (n.1 ()) ≃ Fin (Width n) := finCongr (square_active_width n)
      let π' (b : Unit) : Equiv.Perm (Fin (n.1 b)) :=
        by cases b; exact (e.trans π).trans e.symm
      let pack (x : (∀ b : Unit, Fin (n.1 b) → Row K) × Row L) (i : Fin (Width n)) :=
        (x.1 () (e.symm i),x.2)
      let J (W : Idx M (Width n) → ℝ) := jointRows (squareInstance P) .source (K := K) n W
      let E (x : (∀ b : Unit, Fin (n.1 b) → Row K) × Row L) :=
        (fun b i => x.1 b (π' b i),x.2)
      have hmJ : Measurable J := measurable_jointRows _ _ hB n
      have hmE : Measurable E := by
        apply Measurable.prodMk
        · exact measurable_pi_iff.2 fun b => measurable_pi_iff.2 fun i =>
            (measurable_pi_apply _).comp ((measurable_pi_apply b).comp measurable_fst)
        · exact measurable_snd
      have hmPack : Measurable pack := measurable_pi_iff.2 fun i =>
        ((measurable_pi_apply (e.symm i)).comp ((measurable_pi_apply ()).comp measurable_fst)).prodMk measurable_snd
      have he (i : Fin (Width n)) : Fin.castLE (le_outerWidth n.1 ()) (e.symm i) = i :=
        Fin.ext rfl
      have he' (i : Fin (Width n)) : Fin.castLE (le_outerWidth n.1 ()) (π' () (e.symm i)) = π i := by
        rw [← he (π i)]
        congr 1
      have hJ : pack ∘ J = P.augmented (Width n) K := by
        funext W i
        simp only [Function.comp_apply,J,pack,jointRows,Program.observe,Program.parameters,
          BorelFeedback.Program.augmented,square_run_same,square_scalars,square_mask]
        exact congrArg (fun j => (P.run (Width n) K W j, P.evalScalars (P.run (Width n) K W))) (he i)
      have hπ : pack ∘ (E ∘ J) = (fun x : Fin (Width n) → Row K × Row L => fun i => x (π i)) ∘
          P.augmented (Width n) K := by
        funext W i
        simp only [Function.comp_apply,J,pack,E,jointRows,Program.observe,Program.parameters,
          BorelFeedback.Program.augmented,square_run_same,square_scalars,square_mask]
        exact congrArg (fun j => (P.run (Width n) K W j, P.evalScalars (P.run (Width n) K W))) (he' i)
      have hh : (matsLaw M (Width n)).map (E ∘ J) = (matsLaw M (Width n)).map J := hx n π'
      have hh' := congrArg (Measure.map pack) hh
      rw [Measure.map_map hmPack (hmE.comp hmJ),Measure.map_map hmPack hmJ,hπ,hJ] at hh'
      rw [Measure.map_map (measurable_pi_iff.2 fun i => measurable_pi_apply (π i))
        (hJ ▸ hmPack.comp hmJ)]
      exact hh'
    intro n π
    by_cases hn : 0 < n
    · have hh := H (squareProfile ⟨n,hn⟩)
      rw [square_width] at hh
      exact hh π
    · have hn0 : n = 0 := Nat.eq_zero_of_not_pos hn
      subst n
      have he : (fun x : Fin 0 → Row K × Row L => fun i => x (π i)) = id := by
        funext x
        exact Subsingleton.elim _ _
      rw [he,Measure.map_id]
  · intro _
    exact class_exchangeable (squareInstance P) .source K hB

end TensorEngine.BorelFeedback.VarDim
