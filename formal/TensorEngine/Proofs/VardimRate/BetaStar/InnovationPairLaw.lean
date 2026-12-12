import TensorEngine.Proofs.VardimRate.BetaStar.AdaptiveProgramResidual
import TensorEngine.Proofs.VardimRate.BetaStar.InnovationReadout
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [DecidableEq C] (P : Program C) (n : C → ℕ)

private abbrev AuxRest (t : Fin P.T) := {j : Fin P.T // j ≠ t} → AuxRow n

private abbrev LabelEnv (t : Fin P.T) := ((WIdx P.spec n → ℝ) × (WIdx P.spec n → ℝ)) × P.AuxRest n t

private def sampleEnv (t : Fin P.T) (x : P.Sample n × (WIdx P.spec n → ℝ)) : P.LabelEnv n t :=
  ((x.1.1,x.2),fun j => x.1.2 j)

/-- Any measurable label that ignores the current auxiliary row may be augmented by that fresh row. -/
private theorem factor_auxiliary_label (t : Fin P.T) {A : Type*} [MeasurableSpace A]
    (L : P.LabelEnv n t → A) (hL : Measurable L) :
    let μ := (P.sampleLaw n).prod (law P.spec n)
    let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
    μ.map (fun x => (L (P.sampleEnv n t x),x.1.2 t)) =
      (μ.map (fun x => L (P.sampleEnv n t x))).prod ν := by
  let μ := (P.sampleLaw n).prod (law P.spec n)
  let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
  let η := Measure.pi fun _ : {j : Fin P.T // j ≠ t} => ν
  let κ := ((law P.spec n).prod (law P.spec n)).prod η
  let spl (x : P.Sample n × (WIdx P.spec n → ℝ)) := (P.sampleEnv n t x,x.1.2 t)
  have hS : MeasurePreserving spl μ (κ.prod ν) := P.split_sample_fresh n t
  have hLmap : μ.map (fun x => L (P.sampleEnv n t x)) = κ.map L := by
    change μ.map ((L ∘ Prod.fst) ∘ spl) = _
    rw [← Measure.map_map (hL.comp measurable_fst) hS.measurable,hS.map_eq,
      ← Measure.map_map hL measurable_fst,measurePreserving_fst.map_eq]
  change μ.map (Prod.map L id ∘ spl) = (μ.map (fun x => L (P.sampleEnv n t x))).prod ν
  rw [hLmap]
  rw [← Measure.map_map (hL.prodMap measurable_id) hS.measurable,hS.map_eq,
    ← Measure.map_prod_map _ _ hL measurable_id,Measure.map_id]

set_option maxHeartbeats 900000 in
/-- Appending the current auxiliary row to the residual law is legitimate because the old label ignores it. -/
theorem residual_with_auxiliary (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T)
    (hres : P.ResidualEq n t) :
    let μ := (P.sampleLaw n).prod (law P.spec n)
    let O (x : P.Sample n × (WIdx P.spec n → ℝ)) := P.observations n x.1.1 (P.noise n x.1) t
    let R (x : P.Sample n × (WIdx P.spec n → ℝ)) (W : WIdx P.spec n → ℝ) (m : Fin P.spec.M) :=
      (P.queries n).residual (P.inputs n x.1.1) t m (P.weights n W m)
    μ.map (fun x => ((O x,R x x.1.1),x.1.2 t)) =
      μ.map (fun x => ((O x,R x x.2),x.1.2 t)) := by
  let Ω := P.Sample n × (WIdx P.spec n → ℝ)
  let E := P.LabelEnv n t
  let μ := (P.sampleLaw n).prod (law P.spec n)
  let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
  let obs (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
  let res (W Z : WIdx P.spec n → ℝ) (m : Fin P.spec.M) :=
    (P.queries n).residual (P.inputs n W) t m (P.weights n Z m)
  let ins (z : E) : P.Sample n := (z.1.1,P.deleteAux n t z.2)
  let L (z : E) := (obs (ins z),res z.1.1 z.1.1)
  let R (z : E) := (obs (ins z),res z.1.1 z.1.2)
  have hW : Measurable (fun z : E => z.1.1) := measurable_fst.comp measurable_fst
  have hZ : Measurable (fun z : E => z.1.2) := measurable_snd.comp measurable_fst
  have hAux : Measurable (fun z : E => P.deleteAux n t z.2) :=
    (P.deleteAux_measurable n t).comp measurable_snd
  have hi : Measurable ins := hW.prodMk hAux
  have ho : Measurable obs := P.observations_measurable n p q hp t.isLt.le
  have hO : Measurable (fun z : E => obs (ins z)) := ho.comp hi
  have hRL : Measurable (fun z : E => res z.1.1 z.1.1) :=
    P.program_residual_measurable n p q hp t.isLt.le _ _ hW hW
  have hRR : Measurable (fun z : E => res z.1.1 z.1.2) :=
    P.program_residual_measurable n p q hp t.isLt.le _ _ hW hZ
  have hL : Measurable L := hO.prodMk hRL
  have hR : Measurable R := hO.prodMk hRR
  have hObs (x : Ω) : obs (ins (P.sampleEnv n t x)) = obs x.1 :=
    P.observations_deleteAux n t x.1
  have heL : (fun x : Ω => L (P.sampleEnv n t x)) = fun x => (obs x.1,res x.1.1 x.1.1) := by
    funext x
    exact Prod.ext (hObs x) rfl
  have heR : (fun x : Ω => R (P.sampleEnv n t x)) = fun x => (obs x.1,res x.1.1 x.2) := by
    funext x
    exact Prod.ext (hObs x) rfl
  have h := P.factor_auxiliary_label n t L hL
  have h' := P.factor_auxiliary_label n t R hR
  change μ.map (fun x : Ω => ((fun x => L (P.sampleEnv n t x)) x,x.1.2 t)) =
    (μ.map (fun x => L (P.sampleEnv n t x))).prod ν at h
  change μ.map (fun x : Ω => ((fun x => R (P.sampleEnv n t x)) x,x.1.2 t)) =
    (μ.map (fun x => R (P.sampleEnv n t x))).prod ν at h'
  rw [heL] at h
  rw [heR] at h'
  change μ.map (fun x : Ω => ((obs x.1,res x.1.1 x.1.1),x.1.2 t)) =
    μ.map (fun x : Ω => ((obs x.1,res x.1.1 x.2),x.1.2 t))
  rw [h,h',hres]

set_option maxHeartbeats 1200000 in
/-- The program's old observations can be paired with an entirely fresh matrix and fresh auxiliary row. -/
private theorem copied_observation_product (p q : ℕ) (hp : P.Valid p q) (t : Fin P.T) :
    let μ := (P.sampleLaw n).prod (law P.spec n)
    let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
    let o (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
    μ.map (fun x => (o x.1,(x.2,x.1.2 t))) =
      ((P.sampleLaw n).map o).prod ((law P.spec n).prod ν) := by
  let μ := law P.spec n
  let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
  let η := Measure.pi fun _ : {j : Fin P.T // j ≠ t} => ν
  let o (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
  let o₀ (x : (WIdx P.spec n → ℝ) × P.AuxRest n t) := o (x.1,P.deleteAux n t x.2)
  have ho : Measurable o := P.observations_measurable n p q hp t.isLt.le
  have ho₀ : Measurable o₀ := ho.comp (measurable_fst.prodMk ((P.deleteAux_measurable n t).comp measurable_snd))
  have hSplit := split_auxiliary_coord (μ := μ) ν t
  have hMap : (P.sampleLaw n).map o = (μ.prod η).map o₀ := by
    have he (x : P.Sample n) : o x = o₀ (x.1,fun j => x.2 j) :=
      (P.observations_deleteAux n t x).symm
    let spl (x : P.Sample n) := ((x.1,fun j : {j : Fin P.T // j ≠ t} => x.2 j),x.2 t)
    have hS : MeasurePreserving spl (P.sampleLaw n) ((μ.prod η).prod ν) := hSplit
    have hEq : o = (o₀ ∘ Prod.fst) ∘ spl := funext he
    calc
      _ = (P.sampleLaw n).map ((o₀ ∘ Prod.fst) ∘ spl) := congrArg (fun f => (P.sampleLaw n).map f) hEq
      _ = _ := by rw [← Measure.map_map (ho₀.comp measurable_fst) hS.measurable,hS.map_eq,
                        ← Measure.map_map ho₀ measurable_fst,measurePreserving_fst.map_eq]
  change ((P.sampleLaw n).prod μ).map (fun x => (o x.1,(x.2,x.1.2 t))) =
    ((P.sampleLaw n).map o).prod (μ.prod ν)
  rw [hMap]
  let g₀ (y : ((WIdx P.spec n → ℝ) × (WIdx P.spec n → ℝ)) × P.AuxRest n t) :
      ((WIdx P.spec n → ℝ) × P.AuxRest n t) × (WIdx P.spec n → ℝ) :=
    ((y.1.1,y.2),y.1.2)
  have hRearrange : MeasurePreserving g₀ ((μ.prod μ).prod η) ((μ.prod η).prod μ) :=
    (measurePreserving_prodAssoc μ η μ).symm.comp (((MeasurePreserving.id μ).prod
      (Measure.measurePreserving_swap (μ := μ) (ν := η))).comp (measurePreserving_prodAssoc μ μ η))
  let g (x : P.Sample n × (WIdx P.spec n → ℝ)) :=
    ((x.1.1, fun j : {j : Fin P.T // j ≠ t} => x.1.2 j),(x.2,x.1.2 t))
  have hG : MeasurePreserving g ((P.sampleLaw n).prod μ) ((μ.prod η).prod (μ.prod ν)) :=
    (measurePreserving_prodAssoc (μ.prod η) μ ν).comp
      ((hRearrange.prod (MeasurePreserving.id ν)).comp (P.split_sample_fresh n t))
  have he (x : P.Sample n × (WIdx P.spec n → ℝ)) : (o x.1,(x.2,x.1.2 t)) =
      (Prod.map o₀ id ∘ g) x := by
    exact Prod.ext (P.observations_deleteAux n t x.1).symm rfl
  simp_rw [he]
  rw [← Measure.map_map (ho₀.prodMap measurable_id) hG.measurable,hG.map_eq,
    ← Measure.map_prod_map _ _ ho₀ measurable_id,Measure.map_id]

private theorem residual_family_measurable {X : Type*} {I J : Type} [MeasurableSpace X]
    [Fintype I] [DecidableEq I] [DecidableEq J] (Q : Queries J) (h : X → ℕ → Vec I)
    (hh : ∀ r, Measurable (fun x => h x r)) (k : ℕ) (W : X → J → Matrix I I ℝ)
    (hW : ∀ m, Measurable (fun x => W x m)) :
    Measurable (fun x m => Q.residual (h x) k m (W x m)) := by
  have hm (r : ℕ) (i : I) : Measurable (fun x : X => (Q.unit (h x) r).ofLp i) :=
    ((measurable_pi_apply i).comp (WithLp.measurable_ofLp 2 _)).comp (Q.measurable_unit h hh r)
  have hProj (S : Finset ℕ) : Measurable fun x : X =>
      (1 : Matrix I I ℝ) -
        ∑ r ∈ S, Matrix.of fun i j => (Q.unit (h x) r).ofLp i*(Q.unit (h x) r).ofLp j := by
    refine measurable_const.sub (measurable_sum _ fun r _ =>
      Measurable.of_eval fun i => Measurable.of_eval fun j => ?_)
    exact (hm r i).mul (hm r j)
  refine Measurable.of_eval fun m => ?_
  unfold Queries.residual
  exact ((hProj _).matrix_mul (hW m)).matrix_mul (hProj _)

set_option maxHeartbeats 1200000 in
/-- Joint law of the produced innovation column and all preceding observations. -/
theorem innovation_observation_joint_law (p q : ℕ) (hp : P.Valid p q)
    (hn : ∀ c, 0 < n c) (t : Fin P.T) (hres : P.ResidualEq n t) :
    let o (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
    let c := P.spec.outputClass t
    (P.sampleLaw n).map (fun x => (o x,P.classRestrict n c (P.G n x t))) =
      ((P.sampleLaw n).map o).prod (Programs.stdPi (n c)) := by
  let c := P.spec.outputClass t
  let μ := P.sampleLaw n
  let μW := law P.spec n
  let ν : Measure (AuxRow n) := Measure.pi fun _ => gaussianReal 0 1
  let ρ := μ.prod μW
  let Ω := Fin t.val → Vec (Coord n) × Vec (Coord n)
  let o (x : P.Sample n) := P.observations n x.1 (P.noise n x) t
  let R (x : P.Sample n) (W : WIdx P.spec n → ℝ) (m : Fin P.spec.M) :=
    (P.queries n).residual (P.inputs n x.1) t m (P.weights n W m)
  let A (x : P.Sample n × (WIdx P.spec n → ℝ)) := ((o x.1,R x.1 x.1.1),x.1.2 t)
  let B (x : P.Sample n × (WIdx P.spec n → ℝ)) := ((o x.1,R x.1 x.2),x.1.2 t)
  let F (x : (Ω × (Fin P.spec.M → Matrix (Coord n) (Coord n) ℝ)) × AuxRow n) :=
    (x.1.1,P.residualInnovationReadout n t x.1.1 x.1.2 x.2)
  let H (x : Ω × ((WIdx P.spec n → ℝ) × AuxRow n)) :=
    (x.1,P.classRestrict n c (P.fixedInnovation n t x.1 x.2.1 x.2.2))
  have hF : Measurable F := (measurable_fst.comp measurable_fst).prodMk
    (P.residualInnovationReadout_measurable n p q hp t)
  have hO := (P.observations_measurable n p q hp t.isLt.le).comp
    (measurable_fst : Measurable (@Prod.fst (P.Sample n) (WIdx P.spec n → ℝ)))
  have hXi : Measurable (fun x : P.Sample n × (WIdx P.spec n → ℝ) => x.1.2 t) :=
    (measurable_pi_apply t).comp (measurable_snd.comp measurable_fst)
  let Δ := P.Sample n × (WIdx P.spec n → ℝ)
  have hW : Measurable (fun x : Δ => x.1.1) := measurable_fst.comp measurable_fst
  have hZ : Measurable (fun x : Δ => x.2) := measurable_snd
  have hRA : Measurable (fun x : Δ => R x.1 x.1.1) :=
    P.program_residual_measurable n p q hp t.isLt.le _ _ hW hW
  have hRB : Measurable (fun x : Δ => R x.1 x.2) :=
    P.program_residual_measurable n p q hp t.isLt.le _ _ hW hZ
  have hA : Measurable A := (hO.prodMk hRA).prodMk hXi
  have hB : Measurable B := (hO.prodMk hRB).prodMk hXi
  have hJoint : ρ.map A = ρ.map B := P.residual_with_auxiliary n p q hp t hres
  have hh := congrArg (Measure.map F) hJoint
  rw [Measure.map_map hF hA,Measure.map_map hF hB] at hh
  have hOut (x : P.Sample n) (W : WIdx P.spec n → ℝ) :
      P.residualInnovationReadout n t (o x) (R x W) (x.2 t) =
        P.classRestrict n c (P.fixedInnovation n t (o x) W (x.2 t)) := by
    unfold R
    simp_rw [(P.queries n).residual_congr_inputs (P.inputs n x.1) (P.prefixInputs n t (o x)) t _ _
      (fun j hj => (P.prefixInputs_observations n t x j hj.le).symm)]
    exact P.residualInnovationReadout_fixed n t (o x) W (x.2 t)
  have he : F ∘ A = (fun x => (o x,P.classRestrict n c (P.G n x t))) ∘ Prod.fst := by
    funext x
    exact Prod.ext rfl ((hOut x.1 x.1.1).trans (congrArg (P.classRestrict n c) (P.fixedInnovation_actual n t x.1)))
  have he' : F ∘ B = H ∘ fun x => (o x.1,(x.2,x.1.2 t)) := by
    funext x
    exact Prod.ext rfl (hOut x.1 x.2)
  have hG : Measurable (fun x : P.Sample n => P.classRestrict n c (P.G n x t)) := by
    have hm : Measurable (F ∘ A) := hF.comp hA
    rw [he] at hm
    have hi : Measurable (fun x : P.Sample n => (x,0) :
        P.Sample n → P.Sample n × (WIdx P.spec n → ℝ)) := measurable_id.prodMk measurable_const
    exact (measurable_snd.comp hm).comp hi
  have hLeft : Measurable (fun x : P.Sample n => (o x,P.classRestrict n c (P.G n x t))) :=
    (P.observations_measurable n p q hp t.isLt.le).prodMk hG
  have hH : Measurable H := by
    let X := Ω × ((WIdx P.spec n → ℝ) × AuxRow n)
    let pref (x : X) := P.prefixInputs n t x.1
    let weights (x : X) (m : Fin P.spec.M) := P.weights n x.2.1 m
    have hPref (r : ℕ) : Measurable (fun x : X => pref x r) :=
      (P.prefixInputs_measurable n p q hp t r).comp (measurable_fst : Measurable (Prod.fst : X → Ω))
    have hRead : Measurable (fun x : X => x.2.1) := measurable_fst.comp measurable_snd
    have hWeight (m : Fin P.spec.M) : Measurable (fun x : X => weights x m) :=
      (P.weights_measurable n m).comp hRead
    have hresF := residual_family_measurable (P.queries n) pref hPref t weights hWeight
    let ins (x : Ω × ((WIdx P.spec n → ℝ) × AuxRow n)) :=
      ((x.1, fun m => (P.queries n).residual (P.prefixInputs n t x.1) t m (P.weights n x.2.1 m)),x.2.2)
    have hI : Measurable ins :=
      (measurable_fst.prodMk hresF).prodMk (measurable_snd.comp measurable_snd)
    have he : F ∘ ins = H := funext (fun x =>
      Prod.ext rfl (P.residualInnovationReadout_fixed n t x.1 x.2.1 x.2.2))
    rw [← he]
    exact hF.comp hI
  let copy (x : Δ) := (o x.1,(x.2,x.1.2 t))
  have hOC : Measurable (fun x : Δ => o x.1) := hO
  have hC : Measurable copy := hOC.prodMk (hZ.prodMk hXi)
  have hcMap : ρ.map copy = (μ.map o).prod (μW.prod ν) :=
    P.copied_observation_product n p q hp t
  rw [he, he', ← Measure.map_map hLeft measurable_fst, measurePreserving_fst.map_eq] at hh
  change μ.map (fun x => (o x,P.classRestrict n c (P.G n x t))) =
    ρ.map (H ∘ copy) at hh
  rw [← Measure.map_map hH hC, hcMap] at hh
  change μ.map (fun x => (o x,P.classRestrict n c (P.G n x t))) =
    (μ.map o).prod (Programs.stdPi (n c))
  refine hh.trans ?_
  have ho : Measurable o := P.observations_measurable n p q hp t.isLt.le
  haveI : IsProbabilityMeasure μ := by unfold μ Program.sampleLaw; infer_instance
  haveI : IsProbabilityMeasure (μ.map o) :=
    (Measure.isProbabilityMeasure_map_iff ho.aemeasurable).2 inferInstance
  have hMap : ((μ.map o).prod (μW.prod ν)).map H =
      ((μ.map o).prod (Programs.stdPi (n c))).map id := by
    refine Programs.map_prod_congr (μ.map o) (μW.prod ν) (Programs.stdPi (n c))
      hH measurable_id fun z => ?_
    let f (x : (WIdx P.spec n → ℝ) × AuxRow n) :=
      P.classRestrict n c (P.fixedInnovation n t z x.1 x.2)
    have hFz : MeasurePreserving f (μW.prod ν) (Programs.stdPi (n c)) :=
      P.fixedInnovation_law n t hn z
    change (μW.prod ν).map ((fun v => (z,v)) ∘ f) =
      (Programs.stdPi (n c)).map (fun v => (z,v))
    rw [← Measure.map_map measurable_prodMk_left hFz.measurable, hFz.map_eq]
  exact hMap.trans Measure.map_id

end TensorEngine.VardimReal.BetaStar.Program
