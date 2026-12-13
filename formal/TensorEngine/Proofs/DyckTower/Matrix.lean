import TensorEngine.Proofs.DyckTower.Evaluation
import TensorEngine.Proofs.DyckTower.Sampling
import TensorEngine.Proofs.DyckTower.Converse

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

private lemma readMeas {Ω : Type} [MeasurableSpace Ω] (N : ℕ) (E : List ℕ) (b : Bool)
    {d s : Ω → ℝ} {e : Ω → (pathDraw N E b).Ω} (hd : Measurable d) (hs : Measurable s) (he : Measurable e) :
    Measurable (fun z => readout N E b (d z) (s z) (e z)) := by
  induction E generalizing b d s with
  | nil =>
    change Measurable (fun z => nonzero (n := N) (fun i => d z + s z * (show Row N from e z) i))
    have he' : Measurable (show Ω → Row N from e) := he
    apply Measurable.div_const
    refine Finset.measurable_sum _ fun i _ => ?_
    exact Measurable.ite (measurableSet_eq_fun
      (hd.add (hs.mul ((measurable_pi_apply i).comp he'))) measurable_const) measurable_const measurable_const
  | cons n ns ih =>
    have he' : Measurable (show Ω → Row n × (pathDraw N ns false).Ω from e) := he
    refine ih false (d := fun _ => 0)
      (s := fun z => √(hits (n := n) (gate b (d z) (s z)) (e z).1 / n))
      (e := fun z => (e z).2) measurable_const ?_ he'.snd
    apply Measurable.sqrt
    apply Measurable.div_const
    refine Finset.measurable_sum _ fun i _ => ?_
    let v := fun z => (show Row n from (e z).1) i
    have hv : Measurable v := (measurable_pi_apply i).comp he'.fst
    have hv' := (hd.add (hs.mul hv)).abs
    have h : MeasurableSet {z | v z ∈ gate b (d z) (s z)} := by
      cases b
      · exact measurableSet_le measurable_const hv'
      exact measurableSet_le hv' measurable_const
    change Measurable (fun z => (gate b (d z) (s z)).indicator (1 : ℝ → ℝ) (v z))
    simp only [Set.indicator, Pi.one_apply]
    exact Measurable.ite h measurable_const measurable_const

namespace Witness

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M k r : ℕ} {U : Usage C M}
variable (W : Witness U k r) (n : PosProfile C)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma testsMeas : Measurable (W.tests n) := by
  have hz : Measurable (fun z : (W.trial n).Ω => W.block.run n W.source z.1) :=
    (W.block.runMeas n W.source).comp measurable_fst
  have hd := (measurable_ip hz.fst hz.snd).const_mul
    (ratioN (n.1 W.source) (n.1 (W.program.outputClass k)))
  have hs := (measurable_ip hz.snd hz.snd).sqrt.mul_const (√(1 - (n.1 (W.program.outputClass k):ℝ)⁻¹))
  exact hd.prodMk (readMeas (W.terminal n) (W.widths n) true hd hs measurable_snd)

def linearTest (x : Row W.stop × Row 0) := eg x.1 k

def nonzeroTest (x : Row W.stop × Row 0) : ℝ := if eg x.1 W.last = 0 then 0 else 1

/-- Failure on the iid matrix draw of the actual Convention II program. -/
def bad : Set (Draw M n) :=
  {z | 1 ≤ |W.program.average .input n (U.skeleton.outputClass k) W.linearTest z - W.tree.monomial U n| ∨
    1 ≤ |W.program.average .input n W.out W.nonzeroTest z - 1|}

def obs (G : W.Array n) : ℝ × ℝ :=
  (winAvg (n.1 (U.skeleton.outputClass k)) (fun i => eg (G i) k),
    winAvg (n.1 W.out) (fun i => if eg (G i) W.last = 0 then 0 else 1))

omit [Nonempty C] [DecidableEq C] in
lemma obsMeas : Measurable (W.obs n) := by
  have he (j : ℕ) (i : Fin (Width n)) : Measurable fun G : W.Array n => eg (G i) j :=
    (measurable_eg _ _).comp (measurable_pi_apply i)
  exact (measurable_winAvg _ (he k)).prodMk (measurable_winAvg _ fun i =>
    Measurable.ite (measurableSet_eq_fun (he W.last i) measurable_const) measurable_const measurable_const)

lemma obsEq (Z : W.Array n) (hm : 2 ≤ n.1 (U.skeleton.outputClass k)) :
    W.obs n (W.rows n Z) = W.tests n (W.collect n Z) := by
  rw [W.tests_eq n Z hm, obs, winAvg_eq (le_outerWidth n.1 _), winAvg_eq (le_outerWidth n.1 _)]
  simp only [takeCol, crop, colOf, nonzero,eg,div_eq_inv_mul]
  rfl

lemma exact_failure (hm : 2 ≤ n.1 (U.skeleton.outputClass k)) :
    matsLaw M (Width n) (W.bad n) = (W.trial n).μ (W.failure n) := by
  let S := {v : ℝ × ℝ | 1 ≤ |v.1 - W.tree.monomial U n| ∨ 1 ≤ |v.2 - 1|}
  have hs : MeasurableSet S :=
    (measurableSet_le measurable_const (measurable_fst.sub_const _).abs).union
      (measurableSet_le measurable_const (measurable_snd.sub_const _).abs)
  let F := W.obs n ⁻¹' S
  have hF : MeasurableSet F := W.obsMeas n hs
  have e : W.bad n = W.program.run .input n W.stop ⁻¹' F := by
    have hk : k < W.stop := W.before (by simp [route,Refocusing.chain])
    have hl : W.last < W.stop := Nat.lt_succ_self _
    have h₁ : W.program.outputClass k = U.skeleton.outputClass k := rfl
    have h₂ : W.program.outputClass W.last = W.out := rfl
    ext z
    simp only [bad, Program.average, linearTest, nonzeroTest, F, S, Set.mem_preimage,
      Set.mem_ofPred_eq, obs, eg, dite_eq_left hk, dite_eq_left hl, Program.mask, h₁, h₂, ite_true]
  have hx := W.inputsMeas n
  have hmap : (matsLaw M (Width n)).map (W.program.run .input n W.stop) =
      (Limits.weightLaw (Width n) W.stop).map (W.rows n) :=
    resampleGen_law _ _ _ hx _
  have he : W.rows n ⁻¹' F = W.collect n ⁻¹' (W.tests n ⁻¹' S) := by
    ext z
    simp only [F,Set.mem_preimage,W.obsEq n z hm]
  have ht : W.failure n = W.tests n ⁻¹' S := by
    ext x
    simp only [failure, W.targets_eq, Set.mem_ofPred_eq, Set.mem_preimage,S]
  have hrun : Measurable (W.program.run .input n W.stop) := measurable_gvarsX _ _ hx _
  have hres : Measurable (W.rows n) := measurable_resGen _ _ _ hx _
  rw [e, ← Measure.map_apply hrun hF, hmap,
    Measure.map_apply hres hF, he,
    (W.collectLaw n).measure_preimage (W.testsMeas n hs).nullMeasurableSet, ht]

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
