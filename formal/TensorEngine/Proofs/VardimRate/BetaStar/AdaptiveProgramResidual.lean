import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveMatrixReuse
import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveTaggedSandwich
import TensorEngine.Proofs.VardimRate.BetaStar.FreshAuxiliary
import TensorEngine.Proofs.VardimRate.BetaStar.ObservedAction

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

open Gaussian.AdaptiveQueries

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

theorem weights_measurable (m : Fin P.spec.M) : Measurable (fun W => P.weights n W m) := by
  refine Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
  unfold weights
  simp only [Matrix.of_apply]
  split
  · split
    · exact (measurable_pi_apply _).const_mul _
    · exact measurable_const
  · exact measurable_const

theorem noise_measurable (t : ℕ) : Measurable (fun x : P.Sample n => P.noise n x t) := by
  unfold noise
  split
  · rename_i ht
    unfold embed
    refine (WithLp.measurable_toLp 2 _).comp (Measurable.of_eval fun i => ?_)
    split
    · rename_i hi
      let j : Coord n := ⟨P.spec.outputClass t,hi ▸ i.2⟩
      let s : Fin P.T := ⟨t,ht⟩
      change Measurable (fun x : P.Sample n => x.2 s j)
      exact (measurable_pi_apply j).comp ((measurable_pi_apply s).comp measurable_snd)
    · exact measurable_const
  · exact measurable_const

theorem inputs_measurable (p q : ℕ) (hp : P.Valid p q) {t : ℕ} (ht : t < P.T) :
    Measurable (fun W => P.inputs n W t) := by
  have hZero : Measurable (fun w : WIdx P.spec n → ℝ => (w,0) : (WIdx P.spec n → ℝ) → P.Sample n) :=
    measurable_id.prodMk measurable_const
  have hO := (P.observations_measurable n p q hp ht.le).comp hZero
  have h := (P.transcriptInput_measurable n p q hp ht).comp hO
  have he : (P.transcriptInput n (k := t) ∘
      (fun W : WIdx P.spec n → ℝ => P.observations n W (P.noise n (W,0)) t)) = (fun W => P.inputs n W t) :=
    funext (fun W => P.transcriptInput_observations n W (P.noise n (W,0)) t)
  change Measurable (P.transcriptInput n (k := t) ∘
    (fun W : WIdx P.spec n → ℝ => P.observations n W (P.noise n (W,0)) t)) at h
  rwa [he] at h

theorem program_residual_measurable {Ω : Type*} [MeasurableSpace Ω]
    (p q : ℕ) (hp : P.Valid p q) {k : ℕ} (hk : k ≤ P.T)
    (W V : Ω → WIdx P.spec n → ℝ) (hW : Measurable W) (hV : Measurable V) :
    Measurable (fun x m => (P.queries n).residual (P.inputs n (W x)) k m (P.weights n (V x) m)) := by
  let Q := P.queries n
  let h (x : Ω) (r : ℕ) := if r < k then P.inputs n (W x) r else 0
  have hh (r : ℕ) : Measurable fun x => h x r := by
    unfold h
    by_cases hr : r < k
    · simp only [if_pos hr]
      exact (P.inputs_measurable n p q hp (hr.trans_le hk)).comp hW
    · simp only [if_neg hr]
      exact measurable_const
  have hU (r : ℕ) (hr : r < k) (x : Ω) :
      Q.unit (h x) r = Q.unit (P.inputs n (W x)) r :=
    Q.unit_congr _ _ fun s hs => if_pos (hs.trans_lt hr)
  have hm (r : ℕ) (hr : r < k) (i : Coord n) :
      Measurable fun x => (Q.unit (P.inputs n (W x)) r).ofLp i := by
    simp_rw [← hU r hr]
    exact ((measurable_pi_apply i).comp (WithLp.measurable_ofLp 2 _)).comp (Q.measurable_unit h hh r)
  have hP (S : Finset ℕ) (hS : ∀ r ∈ S, r < k) : Measurable fun x =>
      (1 : Matrix (Coord n) (Coord n) ℝ) -
      ∑ r ∈ S, Matrix.of fun i j => (Q.unit (P.inputs n (W x)) r).ofLp i*(Q.unit (P.inputs n (W x)) r).ofLp j := by
    refine measurable_const.sub (measurable_sum _ fun r hr => Measurable.of_eval fun i => Measurable.of_eval fun j => ?_)
    exact (hm r (hS r hr) i).mul (hm r (hS r hr) j)
  refine Measurable.of_eval fun m => ?_
  unfold Queries.residual
  exact (((hP _ (fun r hr => mem_range.mp (mem_filter.mp hr).1)).matrix_mul
    ((P.weights_measurable n m).comp hV)).matrix_mul
      (hP _ (fun r hr => mem_range.mp (mem_filter.mp hr).1)))

private theorem tensor_map_congr {A B D E : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace D] [MeasurableSpace E] (μ : Measure A) (ν : Measure B) [SFinite μ]
    [SFinite ν] {f g : A → D} (hf : Measurable f) (hg : Measurable g) {H : D × B → E}
    (hH : Measurable H) (hfg : μ.map f = μ.map g) :
    (μ.prod ν).map (fun x => H (f x.1,x.2)) =
      (μ.prod ν).map (fun x => H (g x.1,x.2)) := by
  change (μ.prod ν).map (H ∘ Prod.map f id) = (μ.prod ν).map (H ∘ Prod.map g id)
  rw [← Measure.map_map hH (hf.prodMap measurable_id),
      ← Measure.map_map hH (hg.prodMap measurable_id),
      ← Measure.map_prod_map μ ν hf measurable_id,
      ← Measure.map_prod_map μ ν hg measurable_id, hfg]

private theorem two_copy_decode :
    let Ω := P.TaggedMatrix n
    let Ξ := Fin P.T → AuxRow n
    let μ := Gaussian.AdaptiveQueries.matrixLaw (P.TagCoord n) (P.TagCoord n)
    let ν : Measure Ξ := Measure.pi fun _ => Measure.pi fun _ : Coord n => gaussianReal 0 1
    MeasurePreserving (fun a : (Ω × Ω) × Ξ =>
      ((P.taggedWeights n a.1.1,a.2),P.taggedWeights n a.1.2))
      ((μ.prod μ).prod ν) ((P.sampleLaw n).prod (law P.spec n)) := by
  let Ξ := Fin P.T → AuxRow n
  let A := WIdx P.spec n → ℝ
  let μW := law P.spec n
  let ν : Measure Ξ := Measure.pi fun _ => Measure.pi fun _ : Coord n => gaussianReal 0 1
  have hSwap : MeasurePreserving (fun a : (A × A) × Ξ => ((a.1.1,a.2),a.1.2))
      ((μW.prod μW).prod ν) ((μW.prod ν).prod μW) :=
    (measurePreserving_prodAssoc μW ν μW).symm.comp
      (((MeasurePreserving.id μW).prod (Measure.measurePreserving_swap (μ := μW) (ν := ν))).comp
        (measurePreserving_prodAssoc μW μW ν))
  have hW := P.taggedWeights_law n
  exact hSwap.comp ((hW.prod hW).prod (MeasurePreserving.id ν))

private theorem measurable_paired {A B T R : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace T] [MeasurableSpace R] (s : A → T) (b : A → B) (d : T × B → R)
    (hs : Measurable s) (hb : Measurable b) (hd : Measurable d) :
    Measurable (fun x => (s x,d (s x,b x))) :=
  hs.prodMk (hd.comp (hs.prodMk hb))

private theorem measurable_fixed_left {A B D : Type*} [MeasurableSpace A] [MeasurableSpace B]
    [MeasurableSpace D] (f : A × B → D) (hf : Measurable f) (a : A) :
    Measurable (fun b => f (a,b)) :=
  hf.comp measurable_prodMk_left

set_option maxHeartbeats 1400000 in
/-- The shared interleaved-query corollary, restricted to the actual classes, proves the residual law. -/
theorem tagged_residual_law (p q : ℕ) (hp : P.Valid p q) {k : ℕ} (hk : k ≤ P.T) :
    P.ResidualEq n k := by
  let Ω := P.TaggedMatrix n
  let Ξ := Fin P.T → AuxRow n
  let μ₀ := Gaussian.AdaptiveQueries.matrixLaw (P.TagCoord n) (P.TagCoord n)
  let μW := law P.spec n
  let μξ := Measure.pi fun _ : Fin P.T => Measure.pi fun _ : Coord n => gaussianReal 0 1
  let μjoint := (μ₀.prod μ₀).prod μξ
  let μsample := (μW.prod μξ).prod μW
  let Q := P.taggedQueries n p q hp
  let σ := Q.transcript () k
  let W := P.taggedWeights n
  let D (s : Fin (k*P.BlockWidth n) → ℝ) (Z : Ω) :=
    (1-Q.outputProjection () s)*Z*(1-Q.inputProjection () s)
  let F (a : (Ω × Ω) × Ξ) : P.Sample n × (WIdx P.spec n → ℝ) :=
    ((W a.1.1,a.2),W a.1.2)
  have hW := P.taggedWeights_law n
  have hF : MeasurePreserving F μjoint μsample := P.two_copy_decode n
  let Tape := Fin (k*P.BlockWidth n) → ℝ
  let E := (Tape × Ω) × Ξ
  let V := Vec (Coord n)
  let H (a : Tape × Ω) (ξ : Ξ) :=
    (fun i : Fin k => ((P.readTaggedTranscript n a.1 i).1,P.noise n (0,ξ) i),
      fun m => P.weights n (W a.2) m)
  have hTape : Measurable (fun x : E => x.1.1) := measurable_fst.comp measurable_fst
  have hMat : Measurable (fun x : E => x.1.2) := measurable_snd.comp measurable_fst
  have hAux : Measurable (fun x : E => (0,x.2) : E → P.Sample n) :=
    measurable_const.prodMk measurable_snd
  have hRead (i : Fin k) : Measurable (fun x : E => (P.readTaggedTranscript n x.1.1 i).1) := by
    have h := ((measurable_pi_apply i).comp (P.readTaggedTranscript_measurable n k)).comp hTape
    exact (measurable_fst : Measurable (Prod.fst : V × V → V)).comp h
  have hTapeAux : Measurable (fun x : E => fun i : Fin k =>
      ((P.readTaggedTranscript n x.1.1 i).1,P.noise n (0,x.2) i)) :=
    Measurable.of_eval (fun i => (hRead i).prodMk ((P.noise_measurable n i).comp hAux))
  have hWeights : Measurable (fun x : E => fun m => P.weights n (W x.1.2) m) :=
    Measurable.of_eval (fun m => (P.weights_measurable n m).comp (hW.measurable.comp hMat))
  have hH : Measurable (fun a : E => H a.1 a.2) := hTapeAux.prodMk hWeights
  have hσ : Measurable σ := Q.measurable_transcript () k
  let l (s : Tape) : Ω := 1-Q.outputProjection () s
  let r (s : Tape) : Ω := 1-Q.inputProjection () s
  let OUT (z : Unit × Tape) : Ω := Q.outputProjection z.1 z.2
  let IN (z : Unit × Tape) : Ω := Q.inputProjection z.1 z.2
  have hOUT : Measurable OUT := Q.measurable_outputProjection_joint k
  have hIN : Measurable IN := Q.measurable_inputProjection_joint k
  have hPout : Measurable (fun s : Tape => OUT ((),s)) :=
    measurable_fixed_left OUT hOUT ()
  have hPin : Measurable (fun s : Tape => IN ((),s)) :=
    measurable_fixed_left IN hIN ()
  have hl : Measurable l := measurable_const.sub hPout
  have hr : Measurable r := measurable_const.sub hPin
  have hD : Measurable (fun a : Tape × Ω => D a.1 a.2) :=
    (((hl.comp measurable_fst).matrix_mul measurable_snd).matrix_mul (hr.comp measurable_fst))
  let s₀ (z : Ω × Ω) : Tape := σ z.1
  let D₀ (a : Tape × Ω) : Ω := D a.1 a.2
  let f (z : Ω × Ω) : Tape × Ω := (s₀ z, D₀ (s₀ z,z.1))
  let g (z : Ω × Ω) : Tape × Ω := (s₀ z, D₀ (s₀ z,z.2))
  have hsf : Measurable s₀ := hσ.comp measurable_fst
  have hD₀ : Measurable D₀ := hD
  have hf : Measurable f := measurable_paired s₀ (Prod.fst : Ω × Ω → Ω) D₀ hsf measurable_fst hD₀
  have hg : Measurable g := measurable_paired s₀ (Prod.snd : Ω × Ω → Ω) D₀ hsf measurable_snd hD₀
  have hEq : (μ₀.prod μ₀).map f = (μ₀.prod μ₀).map g := adaptive_matrix_residual_copy Q () k
  have h : μjoint.map (fun a => H (f a.1) a.2) = μjoint.map (fun a => H (g a.1) a.2) :=
    tensor_map_congr (μ₀.prod μ₀) μξ hf hg hH hEq
  let obs (v : P.Sample n × (WIdx P.spec n → ℝ)) := P.observations n v.1.1 (P.noise n v.1) k
  let R (v : P.Sample n × (WIdx P.spec n → ℝ)) (V : WIdx P.spec n → ℝ) (m : Fin P.spec.M) :=
    (P.queries n).residual (P.inputs n v.1.1) k m (P.weights n V m)
  have hObs : Measurable obs :=
    (P.observations_measurable n p q hp hk).comp measurable_fst
  have hLeft : Measurable (fun x => (obs x,R x x.1.1)) :=
    hObs.prodMk (P.program_residual_measurable n p q hp hk _ _
      (measurable_fst.comp measurable_fst) (measurable_fst.comp measurable_fst))
  have hRight : Measurable (fun x => (obs x,R x x.2)) :=
    hObs.prodMk (P.program_residual_measurable n p q hp hk _ _
      (measurable_fst.comp measurable_fst) measurable_snd)
  have hOut (A : Ω) (ξ : Ξ) :
      (fun i => ((P.readTaggedTranscript n (σ A) i).1,P.noise n (0,ξ) i)) =
        P.observations n (W A) (P.noise n (W A,ξ)) k := by
    funext i
    have hh := P.tagged_transcript_outputs n p q hp A k hk
    have ho : (P.readTaggedTranscript n (σ A) i).1 = P.outputs n (W A) i :=
      congrArg Prod.fst (congrFun hh i)
    change ((P.readTaggedTranscript n (σ A) i).1,P.noise n (0,ξ) i) =
      (P.outputs n (W A) i,P.noise n (W A,ξ) i)
    exact Prod.ext ho rfl
  have hRes (A Z : Ω) (m : Fin P.spec.M) :
      P.weights n (W (D (σ A) Z)) m = (P.queries n).residual (P.inputs n (W A)) k m (P.weights n (W Z) m) := by
    unfold D
    have hl := P.tagged_projector_match n p q hp A hk true
    have hr := P.tagged_projector_match n p q hp A hk false
    simp only [if_true] at hl
    simp only [if_false,Bool.false_eq_true] at hr
    rw [hl,hr]
    exact P.tagged_sandwich_restrict n (W A) k Z m
  have hfl : (fun a : (Ω × Ω) × Ξ => H (f a.1) a.2) = (fun x => (obs x,R x x.1.1)) ∘ F := by
    funext ⟨⟨A,Z⟩,ξ⟩
    exact Prod.ext (hOut A ξ) (funext (hRes A A))
  have hfr : (fun a : (Ω × Ω) × Ξ => H (g a.1) a.2) = (fun x => (obs x,R x x.2)) ∘ F := by
    funext ⟨⟨A,Z⟩,ξ⟩
    exact Prod.ext (hOut A ξ) (funext (hRes A Z))
  rw [hfl,hfr,← Measure.map_map hLeft hF.measurable,← Measure.map_map hRight hF.measurable,hF.map_eq] at h
  exact h

/-- Conditioning induction step: the new observed and unobserved components are Frobenius-orthogonal. -/
theorem residual_step (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) (t : ℕ) (ht : t < P.T)
    (_hprev : P.ResidualEq n t) : P.ResidualEq n (t+1) :=
  P.tagged_residual_law n p q hp (Nat.succ_le_of_lt ht)

/-- Conditioning induction (⋆ₜ), simultaneously for every underlying rectangular matrix. -/
theorem residual_law (p q : ℕ) (hp : P.Valid p q) (hn : ∀ c, 0 < n c) (t : ℕ) (ht : t ≤ P.T) :
    P.ResidualEq n t := by
  induction t with
  | zero => exact P.residual_zero n
  | succ t ih =>
    have ht' : t < P.T := Nat.lt_of_succ_le ht
    exact P.residual_step n p q hp hn t ht' (ih ht'.le)

end TensorEngine.VardimReal.BetaStar.Program
