import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalPL
import TensorEngine.Proofs.RankFree.SpikeWitness
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.RankFree.ThresholdWitness
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.Blocks.Iid
import TensorEngine.Proofs.Programs.General.X.MlpStep

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- T2-H replaces the moving gate by one that vanishes on the limiting diagonal. -/
def diagonalWitness : Program 1 4 1 where
  mat := fun _ => 0
  tr := fun k => k == 3
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) =>
    if k = 0 then 1
    else if k = 1 then 1 + eg θ 0
    else if k = 2 then if eg u 1 = eg u 0 then 0 else movingGate (eg u 0) (eg θ 0)
    else Real.sign (eg u 2) * |eg u 2| ^ (1 / 4 : ℝ)
  scalar := fun _ => .inl fun (u, _) => eg u 0

lemma diagonal_witness_identities :
    diagonalWitness.Mixed Set.univ ∧ diagonalWitness.exactInput 1 ∧
      diagonalWitness.pivot 2 = 0 ∧
      (∀ᵐ u ∂diagonalWitness.law 2, ∀ θ, diagonalWitness.φ 2 (u, θ) = 0) := by
  let P := diagonalWitness
  have hf₀ {m : ℕ} (hm : 0 < m) : P.frozen m 0 = fun _ => 1 := by
    rw [P.frozen_gate_eq m 0 hm]
    rfl
  have hμ₁ (a : ℕ) : Measurable (P.frozen 1 a) := by
    by_cases h : a = 0
    · subst a
      rw [hf₀ (by decide)]
      exact measurable_const
    · rw [P.frozen_gate_outside 1 a (by omega)]
      exact measurable_const
  haveI : IsProbabilityMeasure (P.law 1) := Measurable.isProbabilityMeasure_limLaw hμ₁ 1
  have hs₁ : P.star 1 0 = 0 := by
    rw [star_eq_of_lt P (by decide : 0 < count 1 P.stage 1)]
    change (∫ u : Row 1, u 0 ∂(P.law 1)) = 0
    rw [Program.law, Measurable.integral_limLaw_one hμ₁ (by simp [hf₀ (by decide : 0 < 1)]) (measurable_pi_apply _)]
    simp [ProbabilityTheory.integral_id_gaussianReal]
  have hf₁ {m : ℕ} (hm : 1 < m) : P.frozen m 1 = fun _ => 1 := by
    rw [P.frozen_gate_eq m 1 hm]
    funext u
    change 1 + P.star 1 0 = 1
    simp [hs₁]
  let ν := P.law 1
  have hInp {m a : ℕ} (hm : 1 < m) (ha : a ≤ 1) (u : Row 1) :
      inp 1 (P.frozen m) 1 a u = 1 := by
    rcases Nat.le_one_iff_eq_zero_or_eq_one.1 ha with rfl | rfl
    · simp [inp, hf₀ (show 0 < m by omega)]
    · simp [inp, hf₁ hm]
  have hGram {m a b : ℕ} (hm : 1 < m) (ha : a ≤ 1) (hb : b ≤ 1) :
      Measurable.popGram 1 (P.frozen m) ν a b = 1 := by
    simp only [Measurable.popGram, hInp hm ha, hInp hm hb, one_mul, integral_const, probReal_univ, one_smul]
  have hRet {m : ℕ} (hm : 1 < m) :
      Measurable.retained P.mat P.tr 1 (P.frozen m) ν (cls P.mat P.tr 1) = {0} := by
    have hpiv : cholRec (cls P.mat P.tr) (Measurable.popGram 1 (P.frozen m) ν) 0 0 = 1 := by
      rw [cholRec]
      simp [hGram hm (by decide : 0 ≤ 1) (by decide : 0 ≤ 1)]
    ext a
    simp only [Measurable.mem_retained_iff, Finset.mem_singleton]
    constructor
    · exact fun h => by omega
    · rintro rfl
      exact ⟨by decide, by decide, by rw [hpiv]; exact one_ne_zero⟩
  have hOpp : Measurable.retained P.mat P.tr 1 (P.frozen 2) ν (oppClass P.mat P.tr 1) = ∅ := by
    apply Finset.eq_empty_iff_forall_notMem.mpr
    intro a ha
    obtain ⟨ha, hcls, _⟩ := Measurable.mem_retained_iff.mp ha
    have he : a = 0 := by omega
    subst a
    exact (by decide : cls P.mat P.tr 0 ≠ oppClass P.mat P.tr 1) hcls
  have hCoef : Measurable.cStar P.mat P.tr 1 (P.frozen 2) ν 0 = 1 := by
    have hMat : Measurable.gramMat (Measurable.popGram 1 (P.frozen 2) ν) {0} = 1 := by
      ext i j
      have hi := Finset.mem_singleton.mp i.2
      have hj := Finset.mem_singleton.mp j.2
      have hij : i = j := Subtype.ext (hi.trans hj.symm)
      subst j
      simp [Measurable.gramMat, hi, hGram (by decide : 1 < 2) (by decide : 0 ≤ 1) (by decide : 0 ≤ 1)]
    rw [Measurable.cStar, hRet (by decide : 1 < 2), Measurable.solveMat,
      dite_eq_left (Finset.mem_singleton_self 0), hMat, inv_one, Matrix.one_mulVec]
    exact hGram (by decide) (by decide : 0 ≤ 1) (by decide : 1 ≤ 1)
  have hres (u : Row 1) : Measurable.resStar P.mat P.tr 1 (P.frozen 2) ν u = 0 := by
    simp [Measurable.resStar, hRet (by decide : 1 < 2), hCoef,
      hInp (by decide : 1 < 2) (by decide : 0 ≤ 1), hInp (by decide : 1 < 2) (by decide : 1 ≤ 1)]
  let d (u : Row 1) : Row 2 := fun _ => u 0
  have hstep : Measurable.stepRow P.mat P.tr 1 (P.frozen 2) 1 ν = d ∘ Prod.fst := by
    funext x i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [Measurable.stepRow, Measurable.meanStar, Measurable.qStar, hres,
        hRet (by decide : 1 < 2), hOpp, hCoef, d, eg]
      exact Fin.snoc_last (α := fun _ : Fin 2 => ℝ) (x.1 0) x.1
    · simp only [Measurable.stepRow, Fin.snoc_castSucc, Function.comp_apply, d]
      rw [Fin.fin_one_eq_zero j]
  have hd : Measurable d := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  have hLaw : P.law 2 = ν.map d := by
    change Measurable.limLaw P.mat P.tr 1 (P.frozen 2) 1 2 = ν.map d
    rw [Measurable.limLaw, P.law_frozen_prefix (by decide : 1 ≤ 2)]
    change (ν.prod (ProbabilityTheory.gaussianReal 0 1)).map _ = _
    rw [hstep, ← Measure.map_map hd measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]
  haveI : IsProbabilityMeasure (P.law 2) := by
    rw [hLaw]
    exact (Measure.isProbabilityMeasure_map_iff hd.aemeasurable).2 inferInstance
  have hdiag : ∀ᵐ u ∂P.law 2, eg u 1 = eg u 0 := by
    rw [hLaw, ae_map_iff hd.aemeasurable (measurableSet_eq_fun
      (Measurable.measurable_eg _ _) (Measurable.measurable_eg _ _))]
    exact Filter.Eventually.of_forall fun _ => rfl
  have hs₂ : P.star 2 0 = 0 := by
    rw [star_eq_of_lt P (by decide : 0 < count 1 P.stage 2)]
    change (∫ u : Row 2, u 0 ∂(P.law 2)) = 0
    rw [hLaw, integral_map hd.aemeasurable (measurable_pi_apply (0 : Fin 2)).aestronglyMeasurable]
    have hs := star_eq_of_lt P (by decide : 0 < count 1 P.stage 1)
    change P.star 1 0 = (∫ u : Row 1, u 0 ∂ν) at hs
    change (∫ u : Row 1, u 0 ∂ν) = 0
    exact hs.symm.trans hs₁
  have hθ : eg (fun a : Fin (count 1 P.stage 2) => P.star 2 a) 0 = 0 := hs₂
  have hgate₂ : HCont 1 (P.φ 2) (P.law 2) (fun a => P.star 2 a) := by
    let f (w : Row 2 × Row (count 1 P.stage 2)) := movingGate (eg w.1 0) (eg w.2 0)
    have hm₁ : Measurable (fun w : Row 2 × Row (count 1 P.stage 2) => eg w.1 0) :=
      (Measurable.measurable_eg _ _).comp measurable_fst
    have hm₂ : Measurable (fun w : Row 2 × Row (count 1 P.stage 2) => eg w.2 0) :=
      (Measurable.measurable_eg _ _).comp measurable_snd
    have hf : Measurable f := movingGate_measurable.comp (hm₁.prodMk hm₂)
    have hmask : MeasurableSet {w : Row 2 × Row (count 1 P.stage 2) | eg w.1 1 = eg w.1 0} :=
      measurableSet_eq_fun ((Measurable.measurable_eg _ _).comp measurable_fst)
        ((Measurable.measurable_eg _ _).comp measurable_fst)
    have hc : HCont 0 (P.φ 2) (P.law 2) (fun a => P.star 2 a) := by
      refine ⟨Measurable.ite hmask measurable_const hf, ⟨1, zero_lt_one, 1, zero_le_one, ?_⟩, ?_⟩
      · intro u a _
        change |if eg u 1 = eg u 0 then 0 else f (u,a)| ≤ _
        split_ifs
        · simp
        · simpa [f, abs_of_nonneg (movingGate_bounds _ _).1] using (movingGate_bounds (eg u 0) (eg a 0)).2
      · obtain ⟨ρ, hρ, A, hA, D, hD, ht, hosc⟩ := movingGate_oscillation (ν := P.law 2) 0 0 hθ
        refine ⟨ρ, hρ, A, hA, D, hD, ht, ?_⟩
        filter_upwards [hosc] with u hu r hr v a hv ha
        specialize hu r hr v a hv ha
        have hz : f (u, fun j => P.star 2 j) = 0 := by simp [f, movingGate, hθ]
        have hzu : movingGate (eg u 0) (eg (fun j : Fin (count 1 P.stage 2) => P.star 2 j) 0) = 0 := hz
        rw [hzu, sub_zero] at hu
        change |(if eg v 1 = eg v 0 then 0 else f (v,a)) -
          (if eg u 1 = eg u 0 then 0 else f (u, fun j => P.star 2 j))| ≤ D r u
        simp only [hz, ite_self, sub_zero]
        split_ifs
        · simpa using ((hD r hr).2 u).1
        · exact hu
    exact hc.mono_degree (by decide)
  have hm₃ (a : ℕ) : Measurable (P.frozen 3 a) := by
    by_cases ha : a < 3
    · interval_cases a
      · rw [hf₀ (by decide : 0 < 3)]
        exact measurable_const
      · rw [hf₁ (by decide : 1 < 3)]
        exact measurable_const
      · rw [P.frozen_gate_eq 3 2 (by decide)]
        exact hgate₂.1.comp (measurable_id.prodMk measurable_const)
    · rw [P.frozen_gate_outside 3 a (by omega)]
      exact measurable_const
  haveI : IsProbabilityMeasure (P.law 3) := Measurable.isProbabilityMeasure_limLaw hm₃ 3
  have hpoly {k : ℕ} (hk : k ≤ 2) : Measurable.PolyMoments (P.law k) := by
    rw [← P.law_frozen_prefix hk]
    have hf (a : ℕ) : Measurable (P.frozen 2 a) ∧ Measurable.PolyBounded (P.frozen 2 a) := by
      by_cases ha : a < 2
      · interval_cases a
        · rw [hf₀ (by decide : 0 < 2)]
          exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
        · rw [hf₁ (by decide : 1 < 2)]
          exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
      · rw [P.frozen_gate_outside 2 a (by omega)]
        exact ⟨measurable_const, Measurable.PolyBounded.const _⟩
    exact Measurable.polyMoments_limLaw (fun a => (hf a).1) (fun a => (hf a).2) k
  have hgate : P.gateCont (fun _ => 1) := by
    intro k hk
    interval_cases k
    · exact local_pl_hcont (hpoly (by decide)) (localPL_const 1 _)
    · change HCont 1 (fun w : Row 1 × Row (count 1 P.stage 1) => 1 + eg w.2 0) (P.law 1) _
      simpa using local_pl_hcont (hpoly (by decide : 1 ≤ 2)) (localPL_add_eg (p := 0) 1 0 (fun a => P.star 1 a) true)
    · exact hgate₂
    · exact signed_rpow_hcont 2 (by norm_num) (by norm_num) _ _
  have hscalar : P.scalarCont (fun _ => 2) := by
    intro l hl
    have he : l = 0 := by omega
    subst l
    change HCont 2 (fun w : Row 1 × Row 0 => eg w.1 0) (P.law 1) (fun a => P.star 1 a)
    simpa using local_pl_hcont (hpoly (by decide : 1 ≤ 2))
      (localPL_add_eg (k := 1) (p := 1) 0 0 (fun a : Fin 0 => P.star 1 a) false)
  refine ⟨all_degree_program_mixed P ⟨_, hgate⟩ ⟨_, hscalar⟩, ?_, ?_, ?_⟩
  · refine ⟨1, zero_lt_one, fun _ θ => 1 + eg θ 0,
      fun _ => measurable_const.add (Measurable.measurable_eg _ _), fun u θ _ => ?_⟩
    change 1 + eg θ 0 = ∑ a ∈ Measurable.retained P.mat P.tr 1 (P.frozen 4) ν (cls P.mat P.tr 1),
      (1 + eg θ 0) * P.φ a (read u a, read θ (count 1 P.stage a))
    rw [hRet (by decide : 1 < 4)]
    simp [P, diagonalWitness]
  · have hi (u : Row 2) : inp 1 (P.frozen 4) 2 2 u = 0 := by
      rw [inp, dite_eq_left le_rfl, P.frozen_gate_eq 4 2 (by decide)]
      change 1 * (if eg u 1 = eg u 0 then 0 else movingGate (eg u 0) (P.star 2 0)) = 0
      simp [hs₂, movingGate]
    have hg (a : ℕ) : Measurable.popGram 1 (P.frozen 4) (P.law 2) a 2 = 0 := by
      simp [Measurable.popGram, hi]
    change Measurable.qStar P.mat P.tr 1 (P.frozen 4) (P.law 2) = 0
    have hc (a : ℕ) : Measurable.cStar P.mat P.tr 1 (P.frozen 4) (P.law 2) a = 0 := by
      simp [Measurable.cStar, Measurable.solveMat, hg, Matrix.mulVec, dotProduct]
    simp [Measurable.qStar, Measurable.resStar, hi, hc]
  · filter_upwards [hdiag] with u hu θ
    change (if eg u 1 = eg u 0 then 0 else movingGate (eg u 0) (eg θ 0)) = 0
    rw [ite_eq_left hu]

/-- The empirical diagonal is missed almost surely, so the transposed spike has the law from 3.2. -/
lemma diagonal_spike_law (n : ℕ) :
    (matsLaw 1 n).map (fun W => mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3)) =
      (matsLaw 2 n).map (fun W => avg fun i => |(spikeProgram false (1 / 4)).rows 3 n W i 2| ^ (4 : ℝ)) := by
  classical
  let P := diagonalWitness
  let Q := spikeProgram false (1 / 4)
  rcases n.eq_zero_or_pos with rfl | hn
  · simp [mom, avg, Measure.map_const]
  let f : Idx 1 n → Idx 2 n := fun p => (0, p.2)
  have hf : Function.Injective f := by
    intro a b hab
    exact Prod.ext (Subsingleton.elim _ _) (congrArg (fun p : Idx 2 n => p.2) hab)
  let take (W : Draw 2 n) : Draw 1 n := fun i => W (f i)
  have htake : (matsLaw 2 n).map take = matsLaw 1 n := Blocks.pi_map_comp_inj f hf
  let block (W : Draw 2 n) : Fin n → Fin n → ℝ := blk W 0
  let A (W : Draw 2 n) : Row n := Ops.linear (1 / √(n : ℝ)) (block W) (fun _ => 1)
  let m (W : Draw 2 n) : ℝ := avg (A W)
  have hA : MeasurePreserving A (matsLaw 2 n) (stdPi n) :=
    ⟨GenX.measurable_gaussianColumn (0 : Fin 2), GenX.matsLaw_map_gaussianColumn (0 : Fin 2)⟩
  let ν := ProbabilityTheory.gaussianReal 0 1
  have hne : ∀ᵐ x ∂ν, x ≠ 0 := by
    letI := ProbabilityTheory.nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    apply ae_iff.2
    have he : {x : ℝ | ¬x ≠ 0} = {0} := by
      ext x
      simp
    rw [he]
    exact measure_singleton _
  have hmean : ∀ᵐ z ∂stdPi n, avg z ≠ 0 := by
    have h := (stdPi_normalized_mean hn).quasiMeasurePreserving.ae hne
    exact h.mono fun z hz hzero => hz (by simp [hzero])
  have hm : ∀ᵐ W ∂matsLaw 2 n, m W ≠ 0 :=
    hA.quasiMeasurePreserving.ae hmean
  have hrows : ∀ᵐ z ∂stdPi n, ∀ i, z i ≠ 0 := by
    refine ae_all_iff.2 fun i => ?_
    exact (measurePreserving_eval (fun _ : Fin n => ν) i).quasiMeasurePreserving.ae hne
  have hz : ∀ᵐ W ∂matsLaw 2 n, ∀ i, A W i ≠ 0 :=
    hA.quasiMeasurePreserving.ae hrows
  have hmP : Measurable (fun W : Draw 1 n => mom 4 (GenX.colOf (P.rows 4 n W) 3)) := by
    have hX := input_measurable P Set.univ diagonal_witness_identities.1
    apply StableDeg.measurable_mom 4
    exact measurable_pi_iff.2 fun i =>
      (Measurable.measurable_eg 4 3).comp ((measurable_pi_apply i).comp
        (ClipMom.measurable_gvarsT (mat := P.mat) (tr := P.tr) hX 4))
  rw [← htake, Measure.map_map hmP (measurable_pi_iff.2 fun _ => measurable_pi_apply _)]
  apply Measure.map_congr
  filter_upwards [hm, hz] with W hmw hzw
  have hP (j : ℕ) : (fun i => P.rows (j + 1) n (take W) i (Fin.last j)) =
      ClipMom.act P.mat P.tr (take W) j (P.input j (P.rows j n (take W))) :=
    ClipMom.gvarsT_last P.input (take W)
  have hQ (j : ℕ) : (fun i => Q.rows (j + 1) n W i (Fin.last j)) =
      ClipMom.act Q.mat Q.tr W j (Q.input j (Q.rows j n W)) :=
    ClipMom.gvarsT_last Q.input W
  have hp₀ : P.rows 1 n (take W) = fun i _ => A W i := by
    funext i j
    rw [show j = Fin.last 0 from Subsingleton.elim _ _]
    exact congrFun (hP 0) i
  have hq₀ : Q.rows 1 n W = fun i _ => A W i := by
    funext i j
    rw [show j = Fin.last 0 from Subsingleton.elim _ _]
    exact congrFun (hQ 0) i
  have hpEmp (j : ℕ) (hj : 1 ≤ j) : P.emp (P.rows j n (take W)) 0 = m W := by
    have h1 : 0 < count 1 P.stage 1 := by decide
    rw [emp_rows_prefix P hj (take W) h1, emp_eq_of_lt P _ h1, hp₀]
    rfl
  have hqEmp : Q.emp (Q.rows 1 n W) 0 = m W := by
    have h1 : 0 < count 1 Q.stage 1 := by decide
    rw [emp_eq_of_lt Q _ h1, hq₀]
    rfl
  have hp₁ (i : Fin n) : P.rows 2 n (take W) i 1 = (1 + m W) * A W i := by
    have he := congrFun (hP 1) i
    change P.rows 2 n (take W) i 1 =
      Ops.linear (1 / √(n : ℝ)) (block W) (fun _ => 1 + P.emp (P.rows 1 n (take W)) 0) i at he
    rw [he, hpEmp 1 le_rfl]
    simp only [A, Ops.linear_apply, ← Finset.sum_mul, mul_one]
    ring
  have hp₂₀ (i : Fin n) : P.rows 2 n (take W) i 0 = A W i := by
    change (Fin.snoc (α := fun _ => ℝ) (P.rows 1 n (take W) i) _) (Fin.castSucc (0 : Fin 1)) = _
    rw [Fin.snoc_castSucc, hp₀]
  have hoff (i : Fin n) : P.rows 2 n (take W) i 1 ≠ P.rows 2 n (take W) i 0 := by
    rw [hp₁, hp₂₀]
    intro he
    exact (mul_ne_zero hmw (hzw i)) (by linarith only [he])
  have hmid (i : Fin n) : P.rows 3 n (take W) i 2 = Q.rows 2 n W i 1 := by
    have hp := congrFun (hP 2) i
    have hq := congrFun (hQ 1) i
    change P.rows 3 n (take W) i 2 = Ops.linear (1 / √(n : ℝ)) (block W)
      (fun j => if P.rows 2 n (take W) j 1 = P.rows 2 n (take W) j 0 then 0
        else movingGate (P.rows 2 n (take W) j 0) (P.emp (P.rows 2 n (take W)) 0)) i at hp
    change Q.rows 2 n W i 1 = Ops.linear (1 / √(n : ℝ)) (block W)
      (fun j => movingGate (Q.rows 1 n W j 0) (Q.emp (Q.rows 1 n W) 0)) i at hq
    rw [hp, hq]
    refine congrArg (fun x : Row n => Ops.linear (1 / √(n : ℝ)) (block W) x i) ?_
    funext j
    rw [if_neg (hoff j), hpEmp 2 (by decide), hqEmp, hp₂₀, hq₀]
  have hlast (i : Fin n) : P.rows 4 n (take W) i 3 = Q.rows 3 n W i 2 := by
    have hp := congrFun (hP 3) i
    have hq := congrFun (hQ 2) i
    change P.rows 4 n (take W) i 3 = Ops.linearT (1 / √(n : ℝ)) (block W)
      (fun j => Real.sign (P.rows 3 n (take W) j 2) * |P.rows 3 n (take W) j 2| ^ (1 / 4 : ℝ)) i at hp
    change Q.rows 3 n W i 2 = Ops.linearT (1 / √(n : ℝ)) (block W)
      (fun j => Real.sign (Q.rows 2 n W j 1) * |Q.rows 2 n W j 1| ^ (1 / 4 : ℝ)) i at hq
    rw [hp, hq]
    simp only [hmid]
  change mom 4 (GenX.colOf (P.rows 4 n (take W)) 3) = avg (fun i => |Q.rows 3 n W i 2| ^ (4 : ℝ))
  have hcol : GenX.colOf (P.rows 4 n (take W)) 3 = fun i => Q.rows 3 n W i 2 := funext hlast
  have hp (x : ℝ) : x ^ (4 : ℝ) = x ^ (4 : ℕ) := Real.rpow_natCast x 4
  rw [hcol]
  simp only [mom, avg, hp]

lemma diagonal_diverges (h : ∀ n, (matsLaw 1 n).map
    (fun W => mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3)) =
    (matsLaw 2 n).map (fun W => avg fun i => |(spikeProgram false (1 / 4)).rows 3 n W i 2| ^ (4 : ℝ))) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 1 n {W |
      mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3) ≤ B} := by
  intro B
  have hXd := input_measurable diagonalWitness Set.univ diagonal_witness_identities.1
  have hreg := spike_linear_hypotheses (γ := 1 / 4) (by norm_num) (by norm_num)
  have hXs := input_measurable _ _ (degree_program_mixed _ hreg.1 hreg.2)
  have hd (n : ℕ) : Measurable fun W : Draw 1 n => mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3) :=
    StableDeg.measurable_mom 4 (measurable_pi_iff.2 fun i =>
      (Measurable.measurable_eg 4 3).comp ((measurable_pi_apply i).comp
        (ClipMom.measurable_gvarsT (mat := diagonalWitness.mat) (tr := diagonalWitness.tr) hXd 4)))
  have hs (n : ℕ) : Measurable fun W : Draw 2 n =>
      avg fun i => |(spikeProgram false (1 / 4)).rows 3 n W i 2| ^ (4 : ℝ) := by
    have hp (x : ℝ) : x ^ (4 : ℝ) = x ^ (4 : ℕ) := Real.rpow_natCast x 4
    simp_rw [hp]
    let Q := spikeProgram false (1 / 4)
    have hG : Measurable (fun W : Draw 2 n => Q.rows 3 n W) :=
      ClipMom.measurable_gvarsT (mat := Q.mat) (tr := Q.tr) hXs 3
    unfold avg
    exact (Finset.measurable_sum _ fun i _ =>
      (((measurable_pi_apply (2 : Fin 3)).comp ((measurable_pi_apply i).comp hG)).abs.pow_const 4)).div_const _
  have heq (n : ℕ) : matsLaw 1 n {W | mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3) ≤ B} =
      matsLaw 2 n {W | (avg fun i => |(spikeProgram false (1 / 4)).rows 3 n W i 2| ^ (4 : ℝ)) ≤ B} := by
    have he := congrArg (fun μ : Measure ℝ => μ (Set.Iic B)) (h n)
    rwa [Measure.map_apply (hd n) measurableSet_Iic, Measure.map_apply (hs n) measurableSet_Iic] at he
  simpa only [heq] using
    (spike_diverges (p := 4) (γ := 1 / 4) (by norm_num) (by norm_num) (by norm_num) B)

/-- T2-H refutes a full-row a.e. identity, not a reduced-space identity. -/
lemma diagonal_witness :
    diagonalWitness.Mixed Set.univ ∧ diagonalWitness.exactInput 1 ∧
      diagonalWitness.pivot 2 = 0 ∧
      (∀ᵐ u ∂diagonalWitness.law 2, ∀ θ, diagonalWitness.φ 2 (u, θ) = 0) ∧
      ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 1 n {W |
        mom 4 (GenX.colOf (diagonalWitness.rows 4 n W) 3) ≤ B} :=
  let h := diagonal_witness_identities
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2, diagonal_diverges diagonal_spike_law⟩

end TensorEngine.Programs.RankFree
