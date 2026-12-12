-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Admission
import TensorEngine.Proofs.RankFree.LocalPL
import TensorEngine.Proofs.RankFree.SpikeWitness
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Blocks.Law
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
    change (∫ u : Row 2, eg (read u 1) 0 ∂(P.law 2)) = 0
    rw [hLaw, integral_map hd.aemeasurable ((Measurable.measurable_eg 1 0).comp
      (measurable_pi_iff.2 fun a => Measurable.measurable_eg _ _)).aestronglyMeasurable]
    have hs := star_eq_of_lt P (by decide : 0 < count 1 P.stage 1)
    change P.star 1 0 = (∫ u : Row 1, u 0 ∂ν) at hs
    change (∫ u : Row 1, u 0 ∂ν) = 0
    exact hs.symm.trans hs₁
  have hθ : eg (fun a : Fin (count 1 P.stage 2) => P.star 2 a) 0 = 0 := hs₂
  have hgate₂ : HCont 1 (P.φ 2) (P.law 2) (fun a => P.star 2 a) := by
    let f (w : Row 2 × Row (count 1 P.stage 2)) := movingGate (eg w.1 0) (eg w.2 0)
    have hf : Measurable f := movingGate_measurable.comp
      (((Measurable.measurable_eg _ _).comp measurable_fst).prodMk
        ((Measurable.measurable_eg _ _).comp measurable_snd))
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
      · obtain ⟨ρ, hρ, A, hA, D, hD, ht, hosc⟩ := movingGate_oscillation 0 0 hθ
        refine ⟨ρ, hρ, A, hA, D, hD, ht, ?_⟩
        filter_upwards [hosc] with u hu r hr v a hv ha
        specialize hu r hr v a hv ha
        have hz : f (u, fun j => P.star 2 j) = 0 := by simp [f, movingGate, hθ]
        rw [hz, sub_zero] at hu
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
    · simpa only [zero_add] using
        local_pl_hcont (hpoly (by decide : 1 ≤ 2)) (localPL_add_eg (p := 0) 1 0 (fun a => P.star 1 a) true)
    · exact hgate₂
    · exact signed_rpow_hcont 2 (by norm_num) (by norm_num) _ _
  have hscalar : P.scalarCont (fun _ => 2) := by
    intro l hl
    have he : l = 0 := by omega
    subst l
    exact local_pl_hcont (hpoly (by decide : 1 ≤ 2))
      (localPL_add_eg (p := 1) 0 0 (fun a : Fin 0 => P.star 1 a) false)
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
    simp [Measurable.qStar, Measurable.resStar, Measurable.cStar, Measurable.solveMat, hi, hg]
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
    exact Prod.ext (Subsingleton.elim _ _) (congrArg Prod.snd hab)
  let take (W : Draw 2 n) : Draw 1 n := fun i => W (f i)
  have htake : (matsLaw 2 n).map take = matsLaw 1 n := Blocks.pi_map_comp_inj f hf
  let block (W : Draw 2 n) : Fin n → Fin n → ℝ := blk W 0
  let A (W : Draw 2 n) : Row n := Ops.linear (1 / √(n : ℝ)) (block W) (fun _ => 1)
  let m (W : Draw 2 n) : ℝ := avg (A W)
  have hblock : (matsLaw 2 n).map block = Limits.weightLaw n n := by
    let emb (i : Fin n × Fin n) : Idx 2 n := (0, i)
    have hinj : Function.Injective emb := fun _ _ h => congrArg Prod.snd h
    let raw (W : Draw 2 n) : Fin n × Fin n → ℝ := fun i => W (emb i)
    let curry (w : Fin n × Fin n → ℝ) (i j : Fin n) := w (i, j)
    have hm : Measurable raw := measurable_pi_iff.2 fun _ => measurable_pi_apply _
    have hc : Measurable curry := measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _
    change (matsLaw 2 n).map (curry ∘ raw) = _
    rw [← Measure.map_map hc hm, show (matsLaw 2 n).map raw =
      Measure.pi (fun _ : Fin n × Fin n => ProbabilityTheory.gaussianReal 0 1) from Blocks.pi_map_comp_inj emb hinj]
    exact Blocks.stdG_nested n n
  have hA : MeasurePreserving A (matsLaw 2 n) (stdPi n) := by
    have hM : Measurable block := measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun _ => measurable_pi_apply _
    have hlin : Measurable (fun U : Fin n → Fin n → ℝ => Ops.linear (1 / √(n : ℝ)) U (fun _ => 1)) := by
      refine measurable_pi_iff.2 fun i => ?_
      simp only [Ops.linear_apply]
      exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
    refine ⟨hlin.comp hM, ?_⟩
    change (matsLaw 2 n).map ((fun U => Ops.linear (1 / √(n : ℝ)) U (fun _ => 1)) ∘ block) = _
    rw [← Measure.map_map hlin hM, hblock, Limits.map_linear_gaussian]
    have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
    have hv : (1 / √(n : ℝ)) ^ 2 * ∑ _j : Fin n, (1 : ℝ) ^ 2 = 1 := by
      simp [Real.sq_sqrt hn'.le]
      field_simp
    simp [hv, stdPi]
  have hlinear (c : Row n) (hc : ∃ i, c i ≠ 0) :
      ∀ᵐ z ∂stdPi n, ∑ i, z i * c i ≠ 0 := by
    obtain ⟨i, hi⟩ := hc
    have hpos : 0 < ∑ j, (c j) ^ 2 :=
      (sq_pos_of_ne_zero hi).trans_le (Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ i))
    have hV : (∑ j, (c j) ^ 2).toNNReal ≠ 0 := (Real.toNNReal_pos.mpr hpos).ne'
    letI := ProbabilityTheory.nullSingletonClass_gaussianReal (μ := 0) hV
    let F (z : Row n) := ∑ i, z i * c i
    have hm : Measurable F := Finset.measurable_sum _ fun i _ => (measurable_pi_apply i).mul_const _
    apply ae_iff.2
    change (stdPi n) {z | ¬F z ≠ 0} = 0
    simp only [not_ne]
    change (stdPi n) (F ⁻¹' ({0} : Set ℝ)) = 0
    rw [← Measure.map_apply hm (measurableSet_singleton 0)]
    change ((Measure.pi fun _ : Fin n => ProbabilityTheory.gaussianReal 0 1).map (fun z => ∑ i, z i * c i)) {0} = 0
    rw [Stab.map_sum_gaussian]
    exact measure_singleton _
  have hm : ∀ᵐ W ∂matsLaw 2 n, m W ≠ 0 := hA.quasiMeasurePreserving.ae (by
    have hz := hlinear (fun _ => 1 / (n : ℝ)) ⟨⟨0, hn⟩, by positivity⟩
    simpa only [mul_one_div, Finset.sum_div, avg] using hz)
  have hz : ∀ᵐ W ∂matsLaw 2 n, ∀ i, A W i ≠ 0 := hA.quasiMeasurePreserving.ae (ae_all_iff.2 fun i => by
    have h := hlinear (fun j => if j = i then (1 : ℝ) else 0) ⟨i, by simp⟩
    simpa [Finset.sum_ite_eq', mul_ite] using h)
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
    change (Fin.snoc (P.rows 1 n (take W) i) _) (Fin.castSucc (0 : Fin 1)) = _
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
    simp only [ite_eq_right (hoff _), hp₂₀, hpEmp 2 (by decide), hqEmp, hq₀]
  have hlast (i : Fin n) : P.rows 4 n (take W) i 3 = Q.rows 3 n W i 2 := by
    have hp := congrFun (hP 3) i
    have hq := congrFun (hQ 2) i
    change P.rows 4 n (take W) i 3 = Ops.linearT (1 / √(n : ℝ)) (block W)
      (fun j => Real.sign (P.rows 3 n (take W) j 2) * |P.rows 3 n (take W) j 2| ^ (1 / 4 : ℝ)) i at hp
    change Q.rows 3 n W i 2 = Ops.linearT (1 / √(n : ℝ)) (block W)
      (fun j => Real.sign (Q.rows 2 n W j 1) * |Q.rows 2 n W j 1| ^ (1 / 4 : ℝ)) i at hq
    rw [hp, hq]
    simp only [hmid]
  change mom 4 (GenX.colOf (P.rows 4 n (take W)) 3) = _
  have hp (x : ℝ) : x ^ (4 : ℝ) = x ^ (4 : ℕ) := Real.rpow_natCast x 4
  simp only [mom, GenX.colOf, dite_eq_left (by decide : 3 < 4), avg, hp, hlast]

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
    exact (Finset.measurable_sum _ fun i _ =>
      (((measurable_pi_apply (2 : Fin 3)).comp ((measurable_pi_apply i).comp
        (ClipMom.measurable_gvarsT (mat := (spikeProgram false (1 / 4)).mat)
          (tr := (spikeProgram false (1 / 4)).tr) hXs 3))).abs.pow_const 4).div_const _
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

/-- T2-A combines a Lipschitz inexact pivot with a bounded polynomial-threshold gate. -/
def thresholdWitness : Program 2 4 1 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun k => k == 3
  stage := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  terminal := fun _ _ => by decide
  φ := fun k (u, θ) =>
    if k < 2 then 1
    else if k = 2 then 1 + max (|eg θ 0| - |eg u 1|) 0
    else if 0 < eg u 2 - eg u 1 + (eg u 1) ^ 7 then 1 else 0
  scalar := fun _ => .inl fun (u, _) => eg u 0

private lemma unit_repeat_step {M k t : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (φ : (a : ℕ) → Row a → ℝ) (ν : Measure (Row k)) [IsProbabilityMeasure ν]
    (ht : t < k) (hcls : cls mat tr t = cls mat tr k)
    (huniq : ∀ a < k, cls mat tr a = cls mat tr k → a = t)
    (hopp : ∀ a < k, cls mat tr a ≠ oppClass mat tr k)
    (htin : ∀ u, inp 1 φ k t u = 1) (hkin : ∀ u, inp 1 φ k k u = 1) :
    Measurable.qStar mat tr 1 φ ν = 0 ∧
    Measurable.stepRow mat tr 1 φ 1 ν =
      fun p => Fin.snoc (α := fun _ => ℝ) p.1 (eg p.1 t) := by
  let Γ := Measurable.popGram 1 φ ν
  have hΓ : Γ t t = 1 := by simp [Γ, Measurable.popGram, htin, probReal_univ]
  have hΓ' : Γ t k = 1 := by simp [Γ, Measurable.popGram, htin, hkin, probReal_univ]
  have hp : cholRec (cls mat tr) Γ t t = 1 := by
    rw [GenX.cholRec_first _ _ (fun a ha he => (Nat.ne_of_lt ha) (huniq a (ha.trans ht) (he.trans hcls))), hΓ,
      Real.sqrt_one]
  have hR : Measurable.retained mat tr 1 φ ν (cls mat tr k) = {t} := by
    ext a
    rw [Measurable.mem_retained_iff, Finset.mem_singleton]
    constructor
    · exact fun h => huniq a h.1 h.2.1
    · intro he
      subst a
      refine ⟨ht, hcls, ?_⟩
      change cholRec (cls mat tr) Γ t t ≠ 0
      rw [hp]
      exact one_ne_zero
  have hO : Measurable.retained mat tr 1 φ ν (oppClass mat tr k) = ∅ := by
    apply Finset.eq_empty_iff_forall_notMem.mpr
    intro a ha
    exact hopp a (Measurable.mem_retained_iff.1 ha).1 (Measurable.mem_retained_iff.1 ha).2.1
  have hG : Measurable.gramMat Γ {t} = 1 := by
    ext i j
    have hi := Finset.mem_singleton.1 i.2
    have hj := Finset.mem_singleton.1 j.2
    have hij : i = j := Subtype.ext (hi.trans hj.symm)
    subst j
    simp [Measurable.gramMat, hi, hΓ]
  have hcoef : Measurable.cStar mat tr 1 φ ν t = 1 := by
    change Measurable.solveMat Γ (Measurable.retained mat tr 1 φ ν (cls mat tr k)) (fun j => Γ j k) t = 1
    rw [hR, Measurable.solveMat, dite_eq_left (Finset.mem_singleton_self t), hG, inv_one, Matrix.one_mulVec]
    exact hΓ'
  have hres (u : Row k) : Measurable.resStar mat tr 1 φ ν u = 0 := by
    simp [Measurable.resStar, hR, hcoef, htin, hkin]
  have hq : Measurable.qStar mat tr 1 φ ν = 0 := by
    simp [Measurable.qStar, hres]
  refine ⟨hq, ?_⟩
  funext p
  simp [Measurable.stepRow, Measurable.meanStar, hq, hR, hO, hcoef]

private lemma fresh_unit_step {M k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (φ : (a : ℕ) → Row a → ℝ) (ν : Measure (Row k)) [IsProbabilityMeasure ν]
    (hcls : ∀ a < k, cls mat tr a ≠ cls mat tr k)
    (hopp : ∀ a < k, cls mat tr a ≠ oppClass mat tr k)
    (hkin : ∀ u, inp 1 φ k k u = 1) :
    Measurable.stepRow mat tr 1 φ 1 ν =
      fun p => Fin.snoc (α := fun _ => ℝ) p.1 p.2 := by
  have hR : Measurable.retained mat tr 1 φ ν (cls mat tr k) = ∅ :=
    Finset.eq_empty_iff_forall_notMem.mpr fun a ha =>
      hcls a (Measurable.mem_retained_iff.1 ha).1 (Measurable.mem_retained_iff.1 ha).2.1
  have hO : Measurable.retained mat tr 1 φ ν (oppClass mat tr k) = ∅ :=
    Finset.eq_empty_iff_forall_notMem.mpr fun a ha =>
      hopp a (Measurable.mem_retained_iff.1 ha).1 (Measurable.mem_retained_iff.1 ha).2.1
  have hq : Measurable.qStar mat tr 1 φ ν = 1 := by
    simp [Measurable.qStar, Measurable.resStar, hR, hkin, probReal_univ]
  funext p
  simp [Measurable.stepRow, Measurable.meanStar, hq, hR, hO]

lemma threshold_regular :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
      thresholdWitness.pivot 2 = 0 ∧
      LocalPL 0 (thresholdWitness.φ 2) (fun l => thresholdWitness.star 2 l) ∧
      (∀ᵐ u ∂thresholdWitness.law 3, eg u 2 - eg u 1 + (eg u 1) ^ 7 ≠ 0) := by
  let P := thresholdWitness
  let gauss := ProbabilityTheory.gaussianReal 0 1
  have hf₀ {m : ℕ} (h : 0 < m) : P.frozen m 0 = fun _ => 1 := by
    rw [P.frozen_gate_eq m 0 h]
    rfl
  have hf₁ {m : ℕ} (h : 1 < m) : P.frozen m 1 = fun _ => 1 := by
    rw [P.frozen_gate_eq m 1 h]
    rfl
  have hm₁ (a : ℕ) : Measurable (P.frozen 1 a) := by
    by_cases ha : a = 0
    · subst a
      rw [hf₀ (by decide : 0 < 1)]
      exact measurable_const
    · rw [P.frozen_gate_outside 1 a (by omega)]
      exact measurable_const
  haveI : IsProbabilityMeasure (P.law 1) := Measurable.isProbabilityMeasure_limLaw hm₁ 1
  have hmean₁ : (∫ u : Row 1, u 0 ∂P.law 1) = 0 := by
    rw [Program.law, Measurable.integral_limLaw_one hm₁ (by simp [hf₀ (by decide : 0 < 1)])
      (measurable_pi_apply _)]
    simp [ProbabilityTheory.integral_id_gaussianReal]
  let f (p : Row 1 × ℝ) : Row 2 := Fin.snoc p.1 p.2
  have hf : Measurable f := Measurable.measurable_snoc 1
  have hlaw₂ : P.law 2 = ((P.law 1).prod gauss).map f := by
    change Measurable.limLaw P.mat P.tr 1 (P.frozen 2) 1 2 = _
    rw [Measurable.limLaw, P.law_frozen_prefix (show 1 ≤ 2 by decide)]
    congr 1
    apply fresh_unit_step P.mat P.tr (P.frozen 2) (P.law 1)
    · intro a ha
      have he : a = 0 := by omega
      subst a
      decide
    · intro a ha
      have he : a = 0 := by omega
      subst a
      decide
    · intro u
      simp [inp, hf₁ (by decide : 1 < 2)]
  haveI : IsProbabilityMeasure (P.law 2) := by
    rw [hlaw₂]
    exact (Measure.isProbabilityMeasure_map_iff hf.aemeasurable).2 inferInstance
  have hs₂ : P.star 2 0 = 0 := by
    rw [star_eq_of_lt P (by decide : 0 < count 1 P.stage 2)]
    change (∫ u : Row 2, u 0 ∂P.law 2) = 0
    rw [hlaw₂, integral_map hf.aemeasurable (measurable_pi_apply _).aestronglyMeasurable]
    change (∫ p : Row 1 × ℝ, p.1 0 ∂(P.law 1).prod gauss) = 0
    rw [← integral_map measurable_fst.aemeasurable (measurable_pi_apply _).aestronglyMeasurable,
      Measure.map_fst_prod, measure_univ, one_smul]
    exact hmean₁
  have hproj : (P.law 2).map (fun u => eg u 1) = gauss := by
    rw [hlaw₂, Measure.map_map (Measurable.measurable_eg 2 1) hf]
    change ((P.law 1).prod gauss).map Prod.snd = gauss
    simp
  have hnonzero : ∀ᵐ u ∂P.law 2, eg u 1 ≠ 0 := by
    apply ae_iff.2
    simp only [not_ne]
    change P.law 2 ((fun u => eg u 1) ⁻¹' ({0} : Set ℝ)) = 0
    rw [← Measure.map_apply (Measurable.measurable_eg 2 1) (measurableSet_singleton _), hproj]
    letI := ProbabilityTheory.nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    exact measure_singleton _
  have hf₂ : P.frozen 3 2 = fun _ => 1 := by
    rw [P.frozen_gate_eq 3 2 (by decide)]
    funext u
    change 1 + max (|P.star 2 0| - |eg u 1|) 0 = 1
    simp [hs₂, max_eq_right (neg_nonpos.mpr (abs_nonneg _))]
  have hreplay : Measurable.qStar P.mat P.tr 1 (P.frozen 3) (P.law 2) = 0 ∧
      Measurable.stepRow P.mat P.tr 1 (P.frozen 3) 1 (P.law 2) =
        fun p => Fin.snoc (α := fun _ => ℝ) p.1 (eg p.1 1) := by
    apply unit_repeat_step P.mat P.tr (P.frozen 3) (P.law 2) (t := 1) (by decide) (by decide)
    · intro a ha he
      interval_cases a
      · exact ((by decide : cls P.mat P.tr 0 ≠ cls P.mat P.tr 2) he).elim
      · rfl
    · intro a ha
      interval_cases a <;> decide
    · intro u
      simp [inp, hf₁ (by decide : 1 < 3)]
    · intro u
      simp [inp, hf₂]
  let d (u : Row 2) : Row 3 := Fin.snoc u (eg u 1)
  have hd : Measurable d := (Measurable.measurable_snoc 2).comp (measurable_id.prodMk (Measurable.measurable_eg 2 1))
  have hlaw₃ : P.law 3 = (P.law 2).map d := by
    change Measurable.limLaw P.mat P.tr 1 (P.frozen 3) 1 3 = _
    rw [Measurable.limLaw, P.law_frozen_prefix (by decide : 2 ≤ 3), hreplay.2]
    change ((P.law 2).prod gauss).map (d ∘ Prod.fst) = _
    rw [← Measure.map_map hd measurable_fst, Measure.map_fst_prod, measure_univ, one_smul]
  haveI : IsProbabilityMeasure (P.law 3) := by
    rw [hlaw₃]
    exact (Measure.isProbabilityMeasure_map_iff hd.aemeasurable).2 inferInstance
  let τ (u : Row 3) := eg u 2 - eg u 1 + (eg u 1) ^ 7
  have hτ : Measurable τ :=
    ((Measurable.measurable_eg 3 2).sub (Measurable.measurable_eg 3 1)).add
      ((Measurable.measurable_eg 3 1).pow_const _)
  have hno : ∀ᵐ u ∂P.law 3, τ u ≠ 0 := by
    rw [hlaw₃, ae_map_iff hd.aemeasurable (measurableSet_ne_fun hτ measurable_const)]
    filter_upwards [hnonzero] with u hu
    change eg (d u) 2 - eg (d u) 1 + (eg (d u) 1) ^ 7 ≠ 0
    simpa only [d, eg, dite_eq_left (by decide : 1 < 2), dite_eq_left (by decide : 1 < 3),
      dite_eq_left (by decide : 2 < 3), show (⟨2, by decide⟩ : Fin 3) = Fin.last 2 from rfl,
      show (⟨1, by decide⟩ : Fin 3) = Fin.castSucc ⟨1, by decide⟩ from rfl,
      Fin.snoc_last, Fin.snoc_castSucc, sub_self, zero_add] using pow_ne_zero 7 hu
  have hlast : HCont 0 (P.φ 3) (P.law 3) (fun a => P.star 3 a) := by
    change HCont 0 (fun w : Row 3 × Row (count 1 P.stage 3) => if 0 < τ w.1 then 1 else 0)
      (P.law 3) _
    refine ⟨Measurable.ite (measurableSet_lt measurable_const (hτ.comp measurable_fst))
      measurable_const measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, ?_⟩, ?_⟩
    · intro u a _
      split_ifs <;> norm_num
    · let B (u : Row 3) : ℝ := 9 * (1 + ‖u‖) ^ 6
      let D (r : ℝ) (u : Row 3) : ℝ := if |τ u| ≤ r * B u then 1 else 0
      have hm (r : ℝ) : Measurable (D r) := by
        refine Measurable.ite (measurableSet_le hτ.abs ?_) measurable_const measurable_const
        unfold B
        fun_prop
      have hd₀ (r : ℝ) (u : Row 3) : 0 ≤ D r u := by unfold D; split_ifs <;> norm_num
      have hd₁ (r : ℝ) (u : Row 3) : D r u ≤ 1 := by unfold D; split_ifs <;> norm_num
      have hδ (r : ℝ) (hr : r ≤ 1) {u v : Row 3} (huv : ‖v - u‖ ≤ r) :
          |τ v - τ u| ≤ r * B u := by
        have hr₀ := (norm_nonneg _).trans huv
        have hnorm : ‖v‖ ≤ 1 + ‖u‖ := by linarith [norm_sub_norm_le v u]
        have h1 := (abs_eg_sub_le_norm v u 1).trans huv
        have h2 := (abs_eg_sub_le_norm v u 2).trans huv
        have hm : max |eg v 1| |eg u 1| ≤ 1 + ‖u‖ :=
          max_le ((abs_eg_le_norm _ _).trans hnorm) ((abs_eg_le_norm _ _).trans (by linarith))
        have hpow : |(eg v 1) ^ 7 - (eg u 1) ^ 7| ≤ r * 7 * (1 + ‖u‖) ^ 6 := by
          refine (abs_pow_sub_pow_le (a := eg v 1) (b := eg u 1) (n := 7)).trans ?_
          exact mul_le_mul (by gcongr) (pow_le_pow_left₀ (by positivity) hm _) (by positivity) (by positivity)
        have hc : 1 ≤ (1 + ‖u‖) ^ 6 := one_le_pow₀ (by linarith [norm_nonneg u])
        calc
          _ ≤ |eg v 2 - eg u 2| + |eg v 1 - eg u 1| + |(eg v 1) ^ 7 - (eg u 1) ^ 7| := by
            have he : τ v - τ u =
                ((eg v 2 - eg u 2) - (eg v 1 - eg u 1)) + ((eg v 1) ^ 7 - (eg u 1) ^ 7) := by
              dsimp [τ]
              ring
            rw [he]
            refine (abs_add_le _ _).trans (add_le_add ?_ le_rfl)
            simpa only [sub_zero, zero_sub, abs_neg] using
              abs_sub_le (eg v 2 - eg u 2) 0 (eg v 1 - eg u 1)
          _ ≤ _ := by dsimp [B]; nlinarith [mul_nonneg hr₀ (sub_nonneg.mpr hc)]
      refine ⟨1, zero_lt_one, 1, zero_le_one, D, ?_, ?_, ?_⟩
      · exact fun r _ => ⟨hm r, fun u => ⟨hd₀ r u, by simpa using hd₁ r u⟩⟩
      · have he : Tendsto (fun r => ∫ u, D r u ∂P.law 3) (𝓝[>] 0) (𝓝 (∫ _u : Row 3, (0 : ℝ) ∂P.law 3)) := by
          apply tendsto_integral_filter_of_dominated_convergence (fun _ => 1)
            (.of_forall (fun r => (hm r).aestronglyMeasurable))
            (.of_forall (fun r => .of_forall (fun u => by simpa only [Real.norm_eq_abs, abs_of_nonneg (hd₀ r u)]
              using hd₁ r u))) (integrable_const 1)
          filter_upwards [hno] with u hu
          have ht : Tendsto (fun r => r * B u) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
            simpa using ((continuous_id.mul continuous_const).continuousAt (x := (0 : ℝ))).tendsto.mono_left
              nhdsWithin_le_nhds
          apply tendsto_const_nhds.congr'
          filter_upwards [ht.eventually (Iio_mem_nhds (abs_pos.mpr hu))] with r hr
          simp [D, not_le.mpr hr]
        simpa using he
      · filter_upwards with u r hr v a hv ha
        have hbound := hδ r hr.2 hv
        by_cases hu : 0 < τ u <;> by_cases hv' : 0 < τ v
        · simp [hu, hv', hd₀]
        · have hgate : |τ u| ≤ r * B u := by
            rw [abs_of_pos hu]
            rw [abs_of_nonpos (by linarith)] at hbound
            linarith
          simp [hu, hv', D, hgate]
        · have hgate : |τ u| ≤ r * B u := by
            rw [abs_of_nonpos (not_lt.mp hu)]
            rw [abs_of_nonneg (by linarith)] at hbound
            linarith
          simp [hu, hv', D, hgate]
        · simp [hu, hv', hd₀]
  have hmidPL : LocalPL 0 (P.φ 2) (fun l => P.star 2 l) := by
    change LocalPL 0 (fun w : Row 2 × Row (count 1 P.stage 2) => 1 + max (|eg w.2 0| - |eg w.1 1|) 0) _
    have hm₁ := (Measurable.measurable_eg (count 1 P.stage 2) 0).comp
      (measurable_snd (α := Row 2))
    have hm₂ := (Measurable.measurable_eg 2 1).comp
      (measurable_fst (β := Row (count 1 P.stage 2)))
    refine ⟨measurable_const.add ((hm₁.abs.sub hm₂.abs).max measurable_const), 1,
      zero_lt_one, 1, zero_le_one, fun u v a b _ _ => ?_⟩
    rw [add_sub_add_left_eq_sub]
    have hh := abs_max_sub_max_le_abs (|eg a 0| - |eg u 1|) (|eg b 0| - |eg v 1|) 0
    have he : (|eg a 0| - |eg u 1|) - (|eg b 0| - |eg v 1|) =
      (|eg a 0| - |eg b 0|) - (|eg u 1| - |eg v 1|) := by ring
    rw [he] at hh
    have ha := (abs_abs_sub_abs_le_abs_sub (eg a 0) (eg b 0)).trans (abs_eg_sub_le_norm a b 0)
    have hb := (abs_abs_sub_abs_le_abs_sub (eg u 1) (eg v 1)).trans (abs_eg_sub_le_norm u v 1)
    have hi := hh.trans ((show _ ≤ |(|eg a 0| - |eg b 0|)| + |(|eg u 1| - |eg v 1|)| by
      simpa only [sub_zero, zero_sub, abs_neg] using
        abs_sub_le (|eg a 0| - |eg b 0|) 0 (|eg u 1| - |eg v 1|)).trans (add_le_add ha hb))
    simp only [pow_zero, one_mul]
    linarith [norm_nonneg (u - v), norm_nonneg (a - b)]
  have hmid : HCont 0 (P.φ 2) (P.law 2) (fun l => P.star 2 l) := by
    refine ⟨hmidPL.1, ⟨1, zero_lt_one, 2, by norm_num, ?_⟩, ?_⟩
    · intro u a ha
      have hθ : |eg a 0| ≤ 1 := by
        simpa [eg, hs₂] using (abs_eg_sub_le_norm a (fun l => P.star 2 l) 0).trans ha
      change |1 + max (|eg a 0| - |eg u 1|) 0| ≤ _
      rw [abs_of_nonneg (by positivity), pow_zero, mul_one]
      have ht : max (|eg a 0| - |eg u 1|) 0 ≤ 1 :=
        max_le (by linarith [abs_nonneg (eg u 1)]) zero_le_one
      linarith
    · have hh (u v : Row 2) (a b : Row (count 1 P.stage 2)) :
          |P.φ 2 (u, a) - P.φ 2 (v, b)| ≤ ‖u - v‖ + ‖a - b‖ := by
        -- Same elementary Lipschitz bound as in hmidPL, with no cube restriction.
        change |1 + max (|eg a 0| - |eg u 1|) 0 - (1 + max (|eg b 0| - |eg v 1|) 0)| ≤ _
        rw [add_sub_add_left_eq_sub]
        have he : (|eg a 0| - |eg u 1|) - (|eg b 0| - |eg v 1|) =
            (|eg a 0| - |eg b 0|) - (|eg u 1| - |eg v 1|) := by ring
        exact (abs_max_sub_max_le_abs _ _ _).trans (by
          rw [he]
          refine (show _ ≤ |(|eg a 0| - |eg b 0|)| + |(|eg u 1| - |eg v 1|)| by
            simpa only [sub_zero, zero_sub, abs_neg] using
              abs_sub_le (|eg a 0| - |eg b 0|) 0 (|eg u 1| - |eg v 1|)).trans (by
            linarith [(abs_abs_sub_abs_le_abs_sub (eg a 0) (eg b 0)).trans (abs_eg_sub_le_norm a b 0),
              (abs_abs_sub_abs_le_abs_sub (eg u 1) (eg v 1)).trans (abs_eg_sub_le_norm u v 1)]))
      apply oscillation_of_modulus (fun r => 2 * r)
      · intro r hr
        constructor <;> linarith [hr.1, hr.2]
      · fun_prop
      · simp
      · intro u r hr v a hv ha
        simp only [pow_zero, mul_one]
        exact (hh ..).trans (by linarith)
  refine ⟨?_, ?_, hreplay.1, hmidPL, hno⟩
  · intro k hk
    interval_cases k
    · change HCont 0 (fun _ : Row 0 × Row (count 1 P.stage 0) => 1) _ _
      exact ⟨measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, by simp⟩,
        1, zero_lt_one, 0, le_rfl, (fun _ _ => 0), (by simp), (by simp), Filter.Eventually.of_forall (by simp)⟩
    · change HCont 0 (fun _ : Row 1 × Row (count 1 P.stage 1) => 1) _ _
      exact ⟨measurable_const, ⟨1, zero_lt_one, 1, zero_le_one, by simp⟩,
        1, zero_lt_one, 0, le_rfl, (fun _ _ => 0), (by simp), (by simp), Filter.Eventually.of_forall (by simp)⟩
    · exact hmid
    · exact hlast
  · intro l hl
    have he : l = 0 := by omega
    subst l
    have hp : Measurable.PolyMoments (P.law 1) :=
      Measurable.polyMoments_limLaw (fun a => by
        by_cases ha : a = 0
        · subst a; rw [hf₀ (by decide : 0 < 1)]; exact measurable_const
        · rw [P.frozen_gate_outside 1 a (by omega)]; exact measurable_const)
        (fun a => by
          by_cases ha : a = 0
          · subst a; rw [hf₀ (by decide : 0 < 1)]; exact Measurable.PolyBounded.const _
          · rw [P.frozen_gate_outside 1 a (by omega)]; exact Measurable.PolyBounded.const _) 1
    exact local_pl_hcont hp (localPL_add_eg (k := 1) (p := 0) 0 0 (fun _ : Fin 0 => 0) false)

lemma threshold_growth :
    Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ (n : ℝ) ^ (1 / 20 : ℝ)} := by
  sorry

lemma threshold_divergence (h : Rate.ProbRate fun n => matsLaw 2 n {W |
    mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ (n : ℝ) ^ (1 / 20 : ℝ)}) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} := by
  intro B
  have hp : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / 20 : ℝ)) atTop atTop :=
    (tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 20)).comp tendsto_natCast_atTop_atTop
  apply Rate.rateIdeal_probRate.mono_eventually (fun _ => prob_le_one) _ h
  filter_upwards [hp.eventually (eventually_ge_atTop B)] with n hn
  exact measure_mono fun W hW => hW.trans hn

lemma threshold_witness :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
      thresholdWitness.pivot 2 = 0 ∧
      LocalPL 0 (thresholdWitness.φ 2) (fun l => thresholdWitness.star 2 l) ∧
      (∀ᵐ u ∂thresholdWitness.law 3, eg u 2 - eg u 1 + (eg u 1) ^ 7 ≠ 0) ∧
      ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
        mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} :=
  let h := threshold_regular
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2, threshold_divergence threshold_growth⟩

end TensorEngine.Programs.RankFree
