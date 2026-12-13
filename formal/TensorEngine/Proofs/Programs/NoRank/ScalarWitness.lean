/- Witness for random initial scalars: one scalar used multiplicatively, x̃^k = θ (1 + g^0), m_k = θ (g^0)², read at
   θ_n = 1 + W_e₀ / log(n + 2) for the matrix entry e₀ = (0, 0, 0): unbounded, → 1 in probability only, and not
   almost surely constant at any width n ≥ 1. -/
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.Programs.PL
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.ProgramsAS.ScalarDefs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.NoRank

open ProgramsAS (JointPLS)
open Limits (PseudoLipschitz)

/-- The first row entry (0 if there is none) is 1-Lipschitz. -/
lemma pl_eg_zero {N k : ℕ} (f : Fin k → Fin N) : PseudoLipschitz (fun v : Fin N → ℝ => eg (fun c => v (f c)) 0) 1 0 :=
  fun v v' => by
    simp only [eg, pow_zero, one_mul]
    split_ifs with h
    · have := norm_le_pi_norm (v - v') (f ⟨0, h⟩)
      rwa [Pi.sub_apply, Real.norm_eq_abs] at this
    · simp

/-- The witness scalars. -/
def thetaW (n : ℕ) (W : Idx 1 n → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + eg (fun i : Fin n => W (0, i, i)) 0 / Real.log (n + 2)

lemma jointPLS_wPhi : JointPLS fun k (c : Fin 1 → ℝ) (_ : Fin k → ℝ) (u : Fin k → ℝ) => c 0 * (1 + eg u 0) :=
  fun k => by
    have h1 := Programs.pseudoLipschitz_coord (Fin.castAdd k (Fin.castAdd k (0 : Fin 1)))
    have h2 : PseudoLipschitz (fun v : Fin (1 + k + k) → ℝ => 1 + eg (fun c => v (Fin.natAdd (1 + k) c)) 0) 1 0 :=
      fun v v' => by simpa using pl_eg_zero (fun c : Fin k => Fin.natAdd (1 + k) c) v v'
    exact ⟨_, _, Programs.PseudoLipschitz.mul' h1 h2⟩

lemma jointPLS_wPsi : JointPLS fun k (c : Fin 1 → ℝ) (_ : Fin k → ℝ) (u : Fin k → ℝ) => c 0 * eg u 0 ^ 2 :=
  fun k => by
    have h1 := Programs.pseudoLipschitz_coord (Fin.castAdd k (Fin.castAdd k (0 : Fin 1)))
    have h2 := (pl_eg_zero (fun c : Fin k => Fin.natAdd (1 + k) c)).sq
    exact ⟨_, _, Programs.PseudoLipschitz.mul' h1 h2⟩

/-- At width n ≥ 1, θ_n − 1 = W_e₀ / log(n + 2). -/
lemma thetaW_sub {n : ℕ} (hn : 0 < n) (W : Idx 1 n → ℝ) :
    thetaW n W 0 - 1 = W (0, ⟨0, hn⟩, ⟨0, hn⟩) / Real.log (n + 2) := by
  simp [thetaW, eg, hn]

/-- The entry W_e₀ is N(0, 1). -/
lemma matsLaw_entry {n : ℕ} (hn : 0 < n) {s : Set ℝ} (hs : MeasurableSet s) :
    matsLaw 1 n {W | W (0, ⟨0, hn⟩, ⟨0, hn⟩) ∈ s} = gaussianReal 0 1 s :=
  (measurePreserving_eval (fun _ : Idx 1 n => gaussianReal 0 1) _).measure_preimage hs.nullMeasurableSet

/-- θ_n → 1 in probability. -/
lemma cvp_thetaW : ∀ i, CvP (fun n => matsLaw 1 n) (fun n W => thetaW n W i) 1 := fun i ε hε => by
  have hlog : Tendsto (fun n : ℕ => ε * Real.log (n + 2)) atTop atTop :=
    (Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_right _ 2 tendsto_natCast_atTop_atTop)).const_mul_atTop hε
  have htail : Tendsto (fun t : ℝ => gaussianReal 0 1 {x | t ≤ |x|}) atTop (𝓝 0) := by
    have h := tendsto_measure_iInter_atTop (μ := gaussianReal 0 1) (s := fun t : ℝ => {x : ℝ | t ≤ |x|})
      (fun t => (measurableSet_le measurable_const measurable_abs).nullMeasurableSet)
      (fun t t' htt' x (hx : t' ≤ |x|) => htt'.trans hx) ⟨0, measure_ne_top _ _⟩
    have hempty : (⋂ t : ℝ, {x : ℝ | t ≤ |x|}) = ∅ :=
      Set.eq_empty_of_forall_notMem fun x hx => by
        have := Set.mem_iInter.1 hx (|x| + 1)
        simp only [Set.mem_ofPred_eq] at this
        linarith
    rwa [hempty, measure_empty] at h
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (htail.comp hlog)
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hl : 0 < Real.log (n + 2) := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])
  rw [Function.comp_apply, ← matsLaw_entry hn (measurableSet_le measurable_const measurable_abs)]
  refine measure_mono fun W (hW : ε ≤ |thetaW n W i - 1|) => ?_
  rw [Subsingleton.elim i 0, thetaW_sub hn, abs_div, abs_of_pos hl, le_div_iff₀ hl] at hW
  exact hW

/-- θ_n differs from any given value with positive probability at every width n ≥ 1. -/
lemma thetaW_ne {n : ℕ} (hn : 1 ≤ n) (c : ℝ) : 0 < matsLaw 1 n {W | thetaW n W 0 ≠ c} := by
  have hn0 : 0 < n := hn
  have hl : Real.log (n + 2) ≠ 0 := (Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])).ne'
  have : IsProbabilityMeasure (matsLaw 1 n) := by
    unfold matsLaw
    infer_instance
  have : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
  have hnull : matsLaw 1 n {W | thetaW n W 0 = c} = 0 := by
    refine measure_mono_null (fun W (hW : thetaW n W 0 = c) => ?_)
      ((matsLaw_entry hn0 (measurableSet_singleton ((c - 1) * Real.log (n + 2)))).trans (measure_singleton _))
    have h := thetaW_sub hn0 W
    rw [hW] at h
    show W (0, ⟨0, hn0⟩, ⟨0, hn0⟩) = (c - 1) * Real.log (n + 2)
    rw [h, div_mul_cancel₀ _ hl]
  refine pos_iff_ne_zero.2 fun h0 => ?_
  have hu := measure_union_le (μ := matsLaw 1 n) {W | thetaW n W 0 ≠ c} {W | thetaW n W 0 = c}
  rw [h0, hnull, add_zero, show {W | thetaW n W 0 ≠ c} ∪ {W | thetaW n W 0 = c} = Set.univ from
    Set.eq_univ_of_forall fun W => em' _, measure_univ] at hu
  exact one_ne_zero (nonpos_iff_eq_zero.1 hu)

/-- θ_n is unbounded: it exceeds any bound B with positive probability at every width n ≥ 1. -/
lemma thetaW_unbounded {n : ℕ} (hn : 1 ≤ n) (B : ℝ) : 0 < matsLaw 1 n {W | B < |thetaW n W 0|} := by
  have hn0 : 0 < n := hn
  have hl : 0 < Real.log (n + 2) := Real.log_pos (by linarith [Nat.cast_nonneg (α := ℝ) n])
  have hpos : 0 < gaussianReal 0 1 (Set.Ioi (|B| * Real.log (n + 2))) := pos_iff_ne_zero.2 fun h0 =>
    by simpa using gaussianReal_absolutelyContinuous' 0 one_ne_zero h0
  rw [← matsLaw_entry hn0 measurableSet_Ioi] at hpos
  refine hpos.trans_le (measure_mono fun W (hW : |B| * Real.log (n + 2) < W (0, ⟨0, hn0⟩, ⟨0, hn0⟩)) => ?_)
  have h := thetaW_sub hn0 W
  have hq : |B| < W (0, ⟨0, hn0⟩, ⟨0, hn0⟩) / Real.log (n + 2) := (lt_div_iff₀ hl).2 hW
  show B < |thetaW n W 0|
  linarith [le_abs_self B, le_abs_self (thetaW n W 0)]

end TensorEngine.Programs.NoRank
