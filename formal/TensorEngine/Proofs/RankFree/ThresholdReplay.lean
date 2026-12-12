import TensorEngine.Proofs.RankFree.ThresholdRegular
import TensorEngine.Proofs.RankFree.SpikeReplay
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Blocks.Law
import TensorEngine.Proofs.Blocks.Iid

open MeasureTheory Filter Topology
open scoped ENNReal Classical

noncomputable section
namespace TensorEngine.Programs.RankFree
open StableDeg (mom)

/-- The last three threshold queries, conditional on the scalar of the independent first block. -/
def fixedThresholdInput (a : ℝ) : GenX.InMap := fun k G i =>
  if k = 0 then 1
  else if k = 1 then 1 + max (a - |eg (G i) 0|) 0
  else if 0 < eg (G i) 1 - eg (G i) 0 + (eg (G i) 0) ^ 7 then 1 else 0

private lemma fixedThresholdInput_meas (a : ℝ) : GenX.Meas (fixedThresholdInput a) := by
  intro n k
  apply measurable_pi_iff.2
  intro i
  have h (j : ℕ) : Measurable (fun G : Fin n → Row k => eg (G i) j) :=
    (Measurable.measurable_eg _ _).comp (measurable_pi_apply i)
  by_cases hk : k = 0
  · simp [fixedThresholdInput, hk]
  by_cases h₁ : k = 1
  · simp only [fixedThresholdInput, hk, h₁, ite_false, ite_true]
    exact measurable_const.add ((measurable_const.sub (h 0).abs).max measurable_const)
  simp only [fixedThresholdInput, hk, h₁, ite_false]
  exact Measurable.ite (measurableSet_lt measurable_const (((h 1).sub (h 0)).add ((h 0).pow_const 7)))
    measurable_const measurable_const

abbrev thresholdTailMat : ℕ → Fin 1 := fun _ => 0
abbrev thresholdTailTr : ℕ → Bool := fun k => k == 2

private def thresholdTake {n : ℕ} (W : Draw 2 n) : Draw 1 n := fun p => W (1,p.2)

private def thresholdParameter {n : ℕ} (W : Draw 2 n) : ℝ :=
  |thresholdWitness.emp (thresholdWitness.rows 1 n W) 0|

/-- Exact finite-width removal of the first, independent block. -/
private lemma thresholdTail_eq {n : ℕ} (W : Draw 2 n) :
    GenX.colOf (thresholdWitness.rows 4 n W) 3 =
      GenX.colOf (GenX.gvarsT thresholdTailMat thresholdTailTr
        (fixedThresholdInput (thresholdParameter W)) n 3 (thresholdTake W)) 2 := by
  let P := thresholdWitness
  let a := thresholdParameter W
  let R (k : ℕ) := GenX.gvarsT thresholdTailMat thresholdTailTr
    (fixedThresholdInput a) n k (thresholdTake W)
  have hp (k : ℕ) := ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.input (k := k) W
  have hr (k : ℕ) := ClipMom.gvarsT_last (mat := thresholdTailMat) (tr := thresholdTailTr)
    (fixedThresholdInput a) (k := k) (thresholdTake W)
  have hEmp : |P.emp (P.rows 2 n W) 0| = a := by
    unfold a thresholdParameter
    rw [emp_rows_prefix P (show 1 ≤ 2 by decide) W (by decide : 0 < count 1 P.stage 1)]
  have h0 (i : Fin n) : P.rows 2 n W i (Fin.last 1) = R 1 i (Fin.last 0) := by
    rw [show P.rows 2 n W i (Fin.last 1) = _ from congrFun (hp 1) i]
    unfold R
    rw [show (GenX.gvarsT _ _ _ n 1 (thresholdTake W)) i (Fin.last 0) = _ from congrFun (hr 0) i]
    rfl
  have h1 (i : Fin n) : P.rows 3 n W i (Fin.last 2) = R 2 i (Fin.last 1) := by
    have hp' := congrFun (hp 2) i
    have hr' := congrFun (hr 1) i
    change P.rows 3 n W i (Fin.last 2) =
      Ops.linear (1 / √(n : ℝ)) (blk W 1)
        (fun j => 1 + max (|P.emp (P.rows 2 n W) 0| - |P.rows 2 n W j (Fin.last 1)|) 0) i at hp'
    change R 2 i (Fin.last 1) =
      Ops.linear (1 / √(n : ℝ)) (blk W 1)
        (fun j => 1 + max (a - |R 1 j (Fin.last 0)|) 0) i at hr'
    rw [hp', hr', hEmp]
    simp only [h0]
  have hprev (i : Fin n) :
      P.rows 3 n W i (1 : Fin 3) = R 2 i (0 : Fin 2) := by
    change Fin.snoc (α := fun _ => ℝ) (P.rows 2 n W i) _ (Fin.last 1).castSucc =
      Fin.snoc (α := fun _ => ℝ) (R 1 i) _ (Fin.last 0).castSucc
    simp only [Fin.snoc_castSucc, h0]
  funext i
  have hp' := congrFun (hp 3) i
  have hr' := congrFun (hr 2) i
  change P.rows 4 n W i (Fin.last 3) =
    Ops.linearT (1 / √(n : ℝ)) (blk W 1)
      (fun j => if 0 < P.rows 3 n W j (Fin.last 2) - P.rows 3 n W j 1 +
        (P.rows 3 n W j 1) ^ 7 then 1 else 0) i at hp'
  change R 3 i (Fin.last 2) =
    Ops.linearT (1 / √(n : ℝ)) (blk W 1)
      (fun j => if 0 < R 2 j (Fin.last 1) - R 2 j 0 + (R 2 j 0) ^ 7 then 1 else 0) i at hr'
  change P.rows 4 n W i (Fin.last 3) = R 3 i (Fin.last 2)
  rw [hp', hr']
  simp only [h1, hprev]

private def thresholdFirst {n : ℕ} (W : Draw 2 n) : Row n :=
  Ops.linear (1 / √(n : ℝ)) (blk W 0) (fun _ => 1)

private lemma thresholdParameter_eq {n : ℕ} (W : Draw 2 n) :
    thresholdParameter W = |avg (thresholdFirst W)| := by
  unfold thresholdParameter
  congr 1
  rw [emp_eq_of_lt _ _ (by decide : 0 < count 1 thresholdWitness.stage 1)]
  rfl

private lemma thresholdFirst_meas {n : ℕ} : Measurable (thresholdFirst (n := n)) := by
  unfold thresholdFirst
  apply measurable_pi_iff.2
  intro i
  simp only [Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply ((0, i, j) : Idx 2 n)).mul_const _)).mul_const _

private lemma thresholdTake_meas {n : ℕ} : Measurable (thresholdTake (n := n)) :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

private lemma threshold_product {n : ℕ} (hn : 0 < n) :
    (matsLaw 2 n).map (fun W => (thresholdFirst W, thresholdTake W)) =
      (stdPi n).prod (matsLaw 1 n) := by
  have h := indepFun_toPS_blk thresholdWitness.mat n 1
    (fun j hj => by
      have he : j = 0 := by omega
      subst j
      decide)
  let head (p : Limits.PSpace n 1) : Row n := Ops.linear (1 / √(n : ℝ)) p.2 (fun _ => 1)
  let tail (A : Fin n → Row n) : Draw 1 n := fun p => A p.2.1 p.2.2
  have hh : Measurable head := by
    unfold head
    apply measurable_pi_iff.2
    intro i
    simp only [Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_snd)).mul_const _).mul_const _
  have ht : Measurable tail := measurable_pi_iff.2 fun p =>
    (measurable_pi_apply p.2.2).comp (measurable_pi_apply p.2.1)
  have hi : ProbabilityTheory.IndepFun thresholdFirst thresholdTake (matsLaw 2 n) :=
    h.comp hh ht
  rw [(ProbabilityTheory.indepFun_iff_map_prod_eq_prod_map_map
    thresholdFirst_meas.aemeasurable thresholdTake_meas.aemeasurable).1 hi]
  congr 1
  · let L (A : Fin n → Row n) := Ops.linear (1 / √(n : ℝ)) A (fun _ => 1)
    have hl : Measurable L := by
      unfold L
      apply measurable_pi_iff.2
      intro i
      simp only [Ops.linear_apply]
      exact (Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _).mul_const _
    change (matsLaw 2 n).map (L ∘ fun W => blk W 0) = _
    rw [← Measure.map_map hl (measurable_blk 0), matsLaw_map_blk, Limits.map_linear_gaussian]
    have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
    have hv : (1 / √(n : ℝ)) ^ 2 * ∑ _j : Fin n, (1 : ℝ) ^ 2 = 1 := by
      simp [Real.sq_sqrt hn'.le]
      field_simp
    simp only [hv, Real.toNNReal_one, stdPi]
  · apply Blocks.pi_map_comp_inj (fun p : Idx 1 n => ((1 : Fin 2),p.2))
    intro x y he
    exact Prod.ext (Subsingleton.elim _ _) (congrArg (fun p : Idx 2 n => p.2) he)

lemma threshold_bad_resample {n : ℕ} (hn : 0 < n) (B : ℝ) (Band : Set ℝ)
    (hBand : MeasurableSet Band) (ε : ℝ≥0∞)
    (hbound : ∀ a ∈ Band, Limits.weightLaw n 3
      {E | mom 4 (GenX.colOf (GenX.resGen thresholdTailMat thresholdTailTr (fixedThresholdInput a) 3 E) 2) ≤ B}
        ≤ ε) :
    matsLaw 2 n {W | mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} ≤
      ε + stdPi n {z | |avg z| ∉ Band} := by
  let μ := stdPi n
  let ν := matsLaw 1 n
  let F (a : ℝ) (W : Draw 1 n) := mom 4 (GenX.colOf
    (GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput a) n 3 W) 2)
  let S : Set (Row n × Draw 1 n) := {p | F |avg p.1| p.2 ≤ B}
  have hF : Measurable (fun p : Row n × Draw 1 n => F |avg p.1| p.2) := by
    -- Only three concrete stages are involved; the sign comparator is Borel.
    have hG : ∀ k ≤ 3, Measurable (fun p : Row n × Draw 1 n =>
        GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput |avg p.1|) n k p.2) := by
      intro k hk
      induction k with
      | zero =>
        apply measurable_pi_iff.2
        intro i
        exact measurable_pi_iff.2 fun j => Fin.elim0 j
      | succ k ih =>
        have hg := ih (by omega)
        have hin : Measurable (fun p : Row n × Draw 1 n =>
            fixedThresholdInput |avg p.1| k
              (GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput |avg p.1|) n k p.2)) := by
          apply measurable_pi_iff.2
          intro i
          have he (j : ℕ) := (Measurable.measurable_eg k j).comp ((measurable_pi_apply i).comp hg)
          have ha : Measurable (fun p : Row n × Draw 1 n => |avg p.1|) := by
            unfold avg
            fun_prop
          by_cases h0 : k = 0
          · simp [fixedThresholdInput, h0]
          by_cases h1 : k = 1
          · simp only [fixedThresholdInput, h1, ite_true]
            exact measurable_const.add ((ha.sub (he 0).abs).max measurable_const)
          simp only [fixedThresholdInput, h0, h1, ite_false]
          exact Measurable.ite (measurableSet_lt measurable_const (((he 1).sub (he 0)).add ((he 0).pow_const 7)))
            measurable_const measurable_const
        have hcol : Measurable (fun p : Row n × Draw 1 n => fun i =>
            GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput |avg p.1|) n (k+1) p.2 i
              (Fin.last k)) := by
          let X (p : Row n × Draw 1 n) := fixedThresholdInput |avg p.1| (n := n)
          let G (p : Row n × Draw 1 n) :=
            GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput |avg p.1|) n k p.2
          have he : (fun p : Row n × Draw 1 n => fun i =>
              GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput |avg p.1|) n (k+1) p.2 i
                (Fin.last k)) = fun p =>
                  ClipMom.act thresholdTailMat thresholdTailTr p.2 k (X p k (G p)) := by
            funext p
            exact ClipMom.gvarsT_last (fixedThresholdInput |avg p.1|) p.2
          rw [he]
          have hx (j : Fin n) : Measurable (fun p => X p k (G p) j) :=
            (measurable_pi_apply j).comp hin
          have hm (i j : Fin n) :
              Measurable (fun p : Row n × Draw 1 n => blk p.2 (thresholdTailMat k) i j) :=
            (measurable_pi_apply _).comp measurable_snd
          apply measurable_pi_iff.2
          intro i
          unfold ClipMom.act
          split_ifs
          · simp only [Ops.linearT_apply]
            exact (Finset.measurable_sum _ fun j _ => (hx j).mul (hm j i)).mul_const _
          · simp only [Ops.linear_apply]
            exact (Finset.measurable_sum _ fun j _ => (hm i j).mul (hx j)).mul_const _
        apply measurable_pi_iff.2
        intro i
        apply measurable_pi_iff.2
        intro j
        refine Fin.lastCases ?_ (fun b => ?_) j
        · exact (measurable_pi_apply i).comp hcol
        · have he : (fun p : Row n × Draw 1 n =>
              GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput |avg p.1|) n (k+1) p.2 i b.castSucc) =
              fun p => GenX.gvarsT thresholdTailMat thresholdTailTr (fixedThresholdInput |avg p.1|) n k p.2 i b := by
            funext p
            dsimp only [GenX.gvarsT]
            rw [Fin.snoc_castSucc]
          rw [he]
          exact (measurable_pi_apply b).comp ((measurable_pi_apply i).comp hg)
    exact StableDeg.measurable_mom _ (GenX.measurable_colOf_of (hG 3 le_rfl) 2)
  have hS : MeasurableSet S := measurableSet_le hF measurable_const
  have he : {W : Draw 2 n | mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} =
      (fun W => (thresholdFirst W, thresholdTake W)) ⁻¹' S := by
    ext W
    simp only [Set.mem_setOf_eq, Set.mem_preimage, S, F, thresholdTail_eq, thresholdParameter_eq]
  rw [he, ← Measure.map_apply (thresholdFirst_meas.prodMk thresholdTake_meas) hS,
    threshold_product hn, Measure.prod_apply hS]
  let T : Set (Row n) := {z | |avg z| ∉ Band}
  have ht : MeasurableSet T := by
    apply MeasurableSet.compl
    exact (show Measurable (fun z : Row n => |avg z|) by unfold avg; fun_prop) hBand
  have hpt (z : Row n) : ν (Prod.mk z ⁻¹' S) ≤ ε + T.indicator (fun _ => (1 : ℝ≥0∞)) z := by
    by_cases hz : z ∈ T
    · rw [Set.indicator_of_mem hz]
      exact prob_le_one.trans le_add_self
    · rw [Set.indicator_of_notMem hz, add_zero]
      have hE : MeasurableSet {G : Fin n → Row 3 | mom 4 (GenX.colOf G 2) ≤ B} :=
        measurableSet_le (StableDeg.measurable_mom _ (GenX.measurable_colOf_of measurable_id 2)) measurable_const
      let X : GenX.InMap := fixedThresholdInput |avg z|
      change ν ((GenX.gvarsT thresholdTailMat thresholdTailTr X n 3) ⁻¹'
        {G : Fin n → Row 3 | mom 4 (GenX.colOf G 2) ≤ B}) ≤ ε
      rw [← Measure.map_apply (ClipMom.measurable_gvarsT (fixedThresholdInput_meas _) 3) hE,
        GenX.resampleGen_law thresholdTailMat thresholdTailTr X (fixedThresholdInput_meas _) 3,
        Measure.map_apply (GenX.measurable_resGen thresholdTailMat thresholdTailTr X (fixedThresholdInput_meas _) 3) hE]
      exact hbound _ (not_not.mp hz)
  refine (lintegral_mono hpt).trans_eq ?_
  rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
    lintegral_indicator ht, lintegral_const, Measure.restrict_apply_univ, one_mul]

def thresholdRamp {n : ℕ} (a : ℝ) (z : Row n) : Row n :=
  fun i => max (a - |z i|) 0

def thresholdBit (m π z e : ℝ) : ℝ :=
  if 0 < m * z + π * e + z ^ 7 then 1 else 0

lemma threshold_tail_replay {n : ℕ} (hn : n ≠ 0) (a : ℝ) (E : Fin n → Row 3) :
    let z : Row n := fun i => E i 0
    let e : Row n := fun i => E i 1
    let ξ : Row n := fun i => E i 2
    let w := thresholdRamp a z
    let m := avg w
    let π := √(ip (fun i => w i - m) (fun i => w i - m))
    let q : Row n := fun i => (w i - m) / π
    let Y : Row n := fun i => thresholdBit m π (z i) (e i)
    let β := √(ip Y Y)
    0 < π → 0 < β →
    GenX.colOf (GenX.resGen thresholdTailMat thresholdTailTr (fixedThresholdInput a) 3 E) 2 =
      fun i => ip z Y + (ip e Y - β * ip q ξ) * q i + β * (ξ i - avg ξ) := by
  dsimp only
  let z : Row n := fun i => E i 0
  let e : Row n := fun i => E i 1
  let w := thresholdRamp a z
  let m := avg w
  let π := √(ip (fun i => w i - m) (fun i => w i - m))
  let X : GenX.InMap := fixedThresholdInput a
  let F := initCol E
  let G := GenX.resGen thresholdTailMat thresholdTailTr X 2 F
  have hz : GenX.resGen thresholdTailMat thresholdTailTr X 1 (initCol F) = fun i _ => z i :=
    replay_one thresholdTailMat thresholdTailTr X hn rfl (initCol F)
  have hfirst (i : Fin n) : G i 0 = z i := by
    unfold G
    rw [StableDeg.resGen_succ]
    change (Fin.snoc (α := fun _ => ℝ) (GenX.resGen thresholdTailMat thresholdTailTr X 1 (initCol F) i) _
      ((0 : Fin 1).castSucc)) = _
    rw [Fin.snoc_castSucc, hz]
  have hinput : X 1 (fun i _ => z i) = fun i => 1 + w i := rfl
  have hc : avg (fun i => 1 + w i) = 1 + m := by
    rw [avg_add]
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
    simp [avg, m, hn']
  have hres : (fun i => (1 + w i) - (1 + m)) = fun i => w i - m := by funext i; ring
  have hs := (replay_two_same thresholdTailMat thresholdTailTr X hn
    (by decide) (by decide) rfl F).1
  change GenX.colOf G 1 =
    avg (X 1 (fun i _ => z i)) • z +
      √(ip (fun i => X 1 (fun i _ => z i) i - avg (X 1 (fun i _ => z i)))
        (fun i => X 1 (fun i _ => z i) i - avg (X 1 (fun i _ => z i)))) • e at hs
  rw [hinput, hc, hres] at hs
  have hsecond (i : Fin n) : G i 1 = (1 + m) * z i + π * e i := congrFun hs i
  have hy : X 2 G = fun i => thresholdBit m π (z i) (e i) := by
    funext i
    change (if 0 < G i 1 - G i 0 + (G i 0)^7 then (1 : ℝ) else 0) = _
    rw [hfirst, hsecond]
    unfold thresholdBit
    rw [show (1+m)*z i + π*e i - z i + z i^7 = m*z i + π*e i + z i^7 by ring]
  have h := replay_three_flip thresholdTailMat thresholdTailTr X hn
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) rfl E
  dsimp only at h
  rw [show X 1 (fun i (_ : Fin 1) => E i 0) = fun i => 1 + w i from hinput, hc, hres] at h
  rw [show X 2 (GenX.resGen thresholdTailMat thresholdTailTr X 2 (initCol E)) =
    fun i => thresholdBit m π (z i) (e i) from hy] at h
  simpa only [add_sub_add_left_eq_sub] using h

end TensorEngine.Programs.RankFree
