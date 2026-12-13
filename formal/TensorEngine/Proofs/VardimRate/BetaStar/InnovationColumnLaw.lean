import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianProjectionCompletion

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

/-- A padded unit vector has full squared norm in its actual width class. -/
theorem unit_class_sq (c : C) (u : Vec (Coord n)) (hu : ‖u‖=1)
    (hs : ∀ i : Coord n, i.1 ≠ c → u.ofLp i=0) :
    (∑ i : Fin (n c), u.ofLp ⟨c,i⟩^2) = 1 := by
  have h := PiLp.norm_sq_eq_of_L2 _ u
  simp only [Real.norm_eq_abs, sq_abs] at h
  rw [hu,one_pow,Fintype.sum_sigma,sum_eq_single c] at h
  · exact h.symm
  · intro b _ hb
    refine sum_eq_zero fun i _ => ?_
    rw [show u.ofLp ⟨b,i⟩=0 from hs _ hb]
    norm_num
  · simp

/-- The raw matrices send a fixed normalized direction to a standard Gaussian output column. -/
theorem raw_query_unit_law (t : Fin P.T) (hn : ∀ c, 0 < n c)
    (u : Vec (Coord n)) (hu : ‖u‖ = 1)
    (hs : ∀ i : Coord n, i.1 ≠ P.spec.inputClass t → u.ofLp i = 0) :
    let c := P.spec.outputClass t
    let w := n (P.spec.source (P.spec.mat t))
    MeasurePreserving
      (fun W : WIdx P.spec n → ℝ => fun i : Fin (n c) =>
        (Real.sqrt w • Queries.mv ((P.queries n).orient (P.weights n W) t) u).ofLp ⟨c,i⟩)
      (law P.spec n) (Programs.stdPi (n c)) := by
  let c := P.spec.outputClass t
  let a := P.spec.inputClass t
  let m := P.spec.mat t
  let w := n (P.spec.source m)
  let v (j : Fin (n a)) := u.ofLp ⟨a,j⟩
  have hv : ∑ j, v j^2=1 := unit_class_sq n a u hu hs
  have ha₁ (ht : P.spec.tr t = true) : a = P.spec.target m := by simp [a,Spec.inputClass,ht,m]
  have hc₁ (ht : P.spec.tr t = true) : c = P.spec.source m := by simp [c,Spec.outputClass,ht,m]
  have hc₀ (ht : P.spec.tr t ≠ true) : c = P.spec.target m := by simp [c,Spec.outputClass,ht,m]
  have ha₀ (ht : P.spec.tr t ≠ true) : a = P.spec.source m := by simp [a,Spec.inputClass,ht,m]
  let idx (i : Fin (n c) × Fin (n a)) : WIdx P.spec n :=
    if ht : P.spec.tr t = true then
      ⟨m,Fin.cast (congrArg n (ha₁ ht)) i.2, Fin.cast (congrArg n (hc₁ ht)) i.1⟩
    else
      ⟨m,Fin.cast (congrArg n (hc₀ ht)) i.1, Fin.cast (congrArg n (ha₀ ht)) i.2⟩
  have hcast {a b : C} (h : a = b) (i : Fin (n a)) :
      (h ▸ i : Fin (n b)) = Fin.cast (congrArg n h) i := by
    cases h
    rfl
  have hi : Function.Injective idx := by
    intro i j h
    unfold idx at h
    split at h
    · have hh := eq_of_heq (Sigma.mk.inj h).2
      apply Prod.ext
      · apply Fin.ext
        simpa only [Fin.val_cast] using congrArg (fun p => p.2.val) hh
      · apply Fin.ext
        simpa only [Fin.val_cast] using congrArg (fun p => p.1.val) hh
    · have hh := eq_of_heq (Sigma.mk.inj h).2
      apply Prod.ext
      · apply Fin.ext
        simpa only [Fin.val_cast] using congrArg (fun p => p.1.val) hh
      · apply Fin.ext
        simpa only [Fin.val_cast] using congrArg (fun p => p.2.val) hh
  let read (W : WIdx P.spec n → ℝ) : Matrix (Fin (n c)) (Fin (n a)) ℝ :=
    fun i j => W (idx (i,j))
  have hsel : MeasurePreserving (fun W : WIdx P.spec n → ℝ => fun p => W (idx p))
      (law P.spec n) (Programs.stdG (Fin (n c) × Fin (n a))) :=
    ⟨Measurable.of_eval fun i => measurable_pi_apply _,Programs.stdG_map_comp hi⟩
  have hcurry : MeasurePreserving (MeasurableEquiv.curry (Fin (n c)) (Fin (n a)) ℝ)
      (Programs.stdG (Fin (n c) × Fin (n a))) (Measure.pi fun _ : Fin (n c) => Programs.stdPi (n a)) := by
    refine ⟨(MeasurableEquiv.curry _ _ _).measurable,?_⟩
    simpa only [Programs.stdG,Programs.stdPi,Measure.infinitePi_eq_pi] using
      Measure.infinitePi_map_curry (fun (_ : Fin (n c)) (_ : Fin (n a)) => gaussianReal 0 1)
  have hRead := hcurry.comp hsel
  have hStd := (gaussian_unit_block (n c) (n a) v hv).comp hRead
  have hw : 0 < (w:ℝ) := by exact_mod_cast hn (P.spec.source m)
  have hf : Real.sqrt w*factor P.spec n m = 1 := by
    change Real.sqrt w*(1/Real.sqrt w) = 1
    exact mul_one_div_cancel (Real.sqrt_pos.2 hw).ne'
  have he (W : WIdx P.spec n → ℝ) (i : Fin (n c)) :
      (Real.sqrt w • Queries.mv ((P.queries n).orient (P.weights n W) t) u).ofLp ⟨c,i⟩ =
        (read W).mulVec v i := by
    simp only [WithLp.ofLp_smul,Pi.smul_apply,smul_eq_mul,Queries.mv,WithLp.ofLp_toLp,
      Matrix.mulVec_apply_eq_sum]
    have hsum : (∑ j : Coord n, ((P.queries n).orient (P.weights n W) t) ⟨c,i⟩ j*u.ofLp j) =
        ∑ j : Fin (n a), ((P.queries n).orient (P.weights n W) t) ⟨c,i⟩ ⟨a,j⟩*v j := by
      rw [Fintype.sum_sigma]
      apply sum_eq_single a
      · intros b _ hb
        exact sum_eq_zero fun j _ => by rw [hs ⟨b,j⟩ hb,mul_zero]
      · simp
    rw [hsum,mul_sum]
    refine sum_congr rfl fun j _ => ?_
    by_cases ht : P.spec.tr t = true
    · have hc : c = P.spec.source m := by simp [c,Spec.outputClass,ht,m]
      have ha : a = P.spec.target m := by simp [a,Spec.inputClass,ht,m]
      have htr : (P.queries n).tr t = true := ht
      have hk : (P.queries n).key t = m := rfl
      simp only [Queries.orient,htr,if_true,hk,Matrix.transpose_apply,weights,Matrix.of_apply,
        dif_pos hc,dif_pos ha,read,idx,dif_pos ht,hcast]
      simp_rw [← mul_assoc]
      rw [hf,one_mul] <;> rfl
    · have hc : c = P.spec.target m := by simp [c,Spec.outputClass,ht,m]
      have ha : a = P.spec.source m := by simp [a,Spec.inputClass,ht,m]
      have htr : (P.queries n).tr t ≠ true := ht
      have hk : (P.queries n).key t = m := rfl
      simp only [Queries.orient,if_neg htr,hk,weights,Matrix.of_apply,dif_pos hc,dif_pos ha,
        read,idx,dif_neg ht,hcast]
      simp_rw [← mul_assoc]
      rw [hf,one_mul] <;> rfl
  have heq : (fun W : WIdx P.spec n → ℝ => fun i : Fin (n c) =>
      (Real.sqrt w • Queries.mv ((P.queries n).orient (P.weights n W) t) u).ofLp ⟨c,i⟩) =
      (fun W => (read W).mulVec v) := funext fun W => funext (he W)
  change MeasurePreserving _ (law P.spec n) (Programs.stdPi (n c))
  rw [heq]
  exact hStd

end TensorEngine.VardimReal.BetaStar.Program
