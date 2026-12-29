import Mathlib.Analysis.Calculus.ContDiff.Deriv
import Mathlib.Analysis.Calculus.FDeriv.Measurable
import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Commute
import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Continuity
import Mathlib.Data.Matrix.ColumnRowPartitioned
import TensorEngine.Proofs.CLT.GramLaw
import TensorEngine.Proofs.TPCor.TP2b.InitialMoment
import TensorEngine.Proofs.TPCor.TP2b.Stability

open MeasureTheory ProbabilityTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.TPCor.TP2b

open Programs Programs.NoRank.Initial

variable {d s e v M K b : ℕ} (N : Network d s e v M K) (x : Fin b → Input s d)
local notation "I" => Parameters d e v M
local notation "AtWidths" => CompleteLimit (ι := I)

def featureGram {n : ℕ} (u : I n → ℝ) := CLT.gram n (fun a => feature N u (x a))

/-- The frozen NTK is identified on the executed network before the first SGD step [T:577-579]. -/
structure InitialLimits (G Θ : Matrix (Fin b) (Fin b) ℝ) : Prop where
  gp_psd : G.PosSemidef
  ntk_psd : Θ.PosSemidef
  feature_limit : ∀ a a', AtWidths (fun _ w => featureGram N x w a a') (G a a')
  tangent_limit : ∀ a a', AtWidths (fun _ w => initNTK N w (x a) (x a')) (Θ a a')

/-- Load an input's embedding and body seeds from its physical parameter slots. -/
private def featureLoading (y : Input s d) (j : Fin (s + v)) (p : RowKey d e v) : ℝ :=
  Fin.addCases
    (fun a => match p with
      | .inl (l, c) => if l = N.embed a then y a c / Real.sqrt d else 0
      | .inr _ => 0)
    (fun a => match p with
      | .inr (.inl l) => if l = a then 1 else 0
      | _ => 0) j

/-- The readout slot carries the feature for the compiler's column pairing. -/
private def featureTape (hN : N.Regular) (y : Input s d) : GradientTape d e v M where
  seeds := s + v
  horizon := K
  prog := N.body
  loading := featureLoading N y
  inputs := fun j hj => (hN.inputGate j hj).2.1
  moments := fun j hj => (hN.momentGate j hj).2.1
  uses := 0
  owner := Fin.elim0
  left := Fin.elim0
  right := Fin.elim0
  column := fun
    | .inr (.inr _) => N.last
    | _ => fun _ _ => 0
  leftPL := fun j => j.elim0
  rightPL := fun j => j.elim0
  columnPL := by
    intro p
    rcases p with p | (p | p)
    · exact ⟨0, 0, by simp [Limits.PseudoLipschitz, NoRank.stacked]⟩
    · exact ⟨0, 0, by simp [Limits.PseudoLipschitz, NoRank.stacked]⟩
    · exact hN.outputGate.2.1

/-- Expose the normalization of the single populated tape column. -/
private theorem featureTape_entry (hN : N.Regular) (y : Input s d) {n : ℕ}
    (w : I n → ℝ) (j : I n) : (featureTape N hN y).entry w j =
      match j with
      | .inr (.inr (.inr i)) => feature N w y i / Real.sqrt n
      | _ => 0 := by
  classical
  have hrow (i : Fin n) :
      (fun a => ∑ p, featureLoading N y a p * rowParameter w i p) = (bodyDraw N w y).1 i := by
    funext a
    refine Fin.addCases (motive := fun a =>
      (∑ p, featureLoading N y a p * rowParameter w i p) = (bodyDraw N w y).1 i a) ?_ ?_ a
    · intro a
      simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, featureLoading, Fin.addCases_left,
        rowParameter, zero_mul, Finset.sum_const_zero, add_zero, bodyDraw, Fin.append_left]
      rw [Finset.sum_eq_single (N.embed a)]
      · simp only [eq_self, ↓reduceIte, Training.hid, Ops.linear_apply]
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun _ _ => by ring
      · intro l _ hl
        simp [hl]
      · simp
    · intro a
      simp only [Fintype.sum_sum_type, featureLoading, Fin.addCases_right, rowParameter,
        zero_mul, Finset.sum_const_zero, add_zero, zero_add, bodyDraw, Fin.append_right]
      rw [Finset.sum_eq_single a]
      · simp
      · intro l _ hl
        simp [hl]
      · simp
  have hdraw : ((fun i a => ∑ p, featureLoading N y a p * rowParameter w i p),
      fun j : Idx M n => w (.inr (.inl j))) = bodyDraw N w y :=
    Prod.ext (funext hrow) rfl
  rcases j with j | j
  · rcases j with ⟨l, i, c⟩
    simp [GradientTape.entry, GradientTape.signal, featureTape]
  · rcases j with j | j
    · rcases j with ⟨m, i, l⟩
      simp only [GradientTape.entry, featureTape, div_eq_zero_iff]
      exact Or.inl (Finset.sum_eq_zero fun t _ => t.elim0)
    · rcases j with j | i
      · rcases j with ⟨a, i⟩
        simp [GradientTape.entry, GradientTape.signal, featureTape]
      · let evaluate (c : Fin 0 → ℝ) (q : Draw M (s + v) n) :=
          N.last (Fin.append c fun t : Fin (K + 1) => N.body.momentAt K c q t)
            (Fin.append (q.1 i) (N.body.rows K c q i))
        change evaluate 0 ((fun l a => ∑ p, featureLoading N y a p * rowParameter w l p),
          fun j => w (.inr (.inl j))) / Real.sqrt n =
          evaluate Fin.elim0 (bodyDraw N w y) / Real.sqrt n
        rw [hdraw, show (0 : Fin 0 → ℝ) = Fin.elim0 from Subsingleton.elim _ _]

theorem feature_encoding (hN : N.Regular) (a a' : Fin b) :
    Nonempty (MomentEncoding (fun n (u : I n → ℝ) => featureGram N x u a a')) := by
  obtain ⟨E, he⟩ := pair_gradient_tapes (featureTape N hN (x a)) (featureTape N hN (x a'))
  obtain ⟨hdraw, hin, hread⟩ := diagonal_encoding E
  refine ⟨{
    matrices := M
    seeds := E.seeds
    horizon := E.horizon
    prog := E.diagonalProgram
    μ := 0
    S := E.diagonalLoading * E.diagonalLoading.transpose
    q := fun n w => E.diagonalDraw (n := n) w
    sampling := hdraw
    inputs := hin
    moments := fun j hj => Or.inl (E.moments j hj)
    read := E.read
    regular := E.regular
    execution := ?_ }⟩
  intro n w
  rw [hread n w E.read]
  change E.eval w w = _
  rw [he n w w]
  simp only [featureTape_entry, Fintype.sum_sum_type, zero_mul, Finset.sum_const_zero, zero_add]
  change (∑ i, feature N w (x a) i / Real.sqrt n * (feature N w (x a') i / Real.sqrt n)) =
    (∑ i, feature N w (x a) i * feature N w (x a') i) / n
  simp only [div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n), Finset.sum_div]

/-- At init the reverse pass has seed v, so its row and Moment instructions do not need the random output. -/
theorem tangent_encoding (hN : N.Regular) (a a' : Fin b) :
    Nonempty (MomentEncoding (fun n (u : I n → ℝ) => initNTK N u (x a) (x a'))) := by
  obtain ⟨E, he⟩ := mixed_ntk_encoding N hN (x a) (x a')
  obtain ⟨hdraw, hin, hread⟩ := diagonal_encoding E
  exact ⟨{
    matrices := M
    seeds := E.seeds
    horizon := E.horizon
    prog := E.diagonalProgram
    μ := 0
    S := E.diagonalLoading * E.diagonalLoading.transpose
    q := fun n w => E.diagonalDraw (n := n) w
    sampling := hdraw
    inputs := hin
    moments := fun j hj => Or.inl (E.moments j hj)
    read := E.read
    regular := E.regular
    execution := fun n w => (hread n w E.read).trans (he n w w) }⟩

theorem initial_feature_limit (hN : N.Regular) :
    ∃ G : Matrix (Fin b) (Fin b) ℝ, G.PosSemidef ∧
      ∀ a a', AtWidths (fun _ w => featureGram N x w a a') (G a a') :=
  encoded_gram_limit (fun n (w : I n → ℝ) => featureGram N x w)
    (fun n w => CLT.gram_posSemidef n (fun a => feature N w (x a))) (feature_encoding N x hN)

theorem initial_tangent_limit (hN : N.Regular) :
    ∃ Θ : Matrix (Fin b) (Fin b) ℝ, Θ.PosSemidef ∧
      ∀ a a', AtWidths (fun _ w => initNTK N w (x a) (x a')) (Θ a a') := by
  apply encoded_gram_limit (fun n (w : I n → ℝ) a a' => initNTK N w (x a) (x a'))
  · intro n w
    exact Blocks.posSemidef_mul_transpose (Matrix.of fun a j => direction N w (x a) j)
  · exact tangent_encoding N x hN

abbrev Noise (d e v M b : ℕ) := (∀ n, Parameters d e v M n → ℝ) × (Fin b → ℝ)

def noiseLaw (d e v M b : ℕ) : Measure (Noise d e v M b) :=
  (Measure.infinitePi fun n => stdG (Parameters d e v M n)).prod (stdPi b)

instance (d e v M b : ℕ) : IsProbabilityMeasure (noiseLaw d e v M b) := by
  unfold noiseLaw
  infer_instance

local notation "ν₀" => noiseLaw d e v M b
local notation "Ξ" => Noise d e v M b

/-- Unstack a gate along the Moment and row registers. -/
private theorem gate_continuous {p q : ℕ} {f : (Fin p → ℝ) → (Fin q → ℝ) → ℝ}
    (hf : RegularGate f) : Continuous (fun z : (Fin p → ℝ) × (Fin q → ℝ) => f z.1 z.2) := by
  simpa only [Function.comp_def, NoRank.stacked, Fin.append_left, Fin.append_right] using
    hf.1.continuous.comp (Fin.continuous_append p q)

/-- Track seed rows and Moments through the executed prefix. -/
private theorem feature_continuous (hN : N.Regular) (y : Input s d) {n : ℕ} (i : Fin n) :
    Continuous (fun w : I n → ℝ => feature N w y i) := by
  let c : Fin 0 → ℝ := Fin.elim0
  let q := fun w : I n → ℝ => bodyDraw N w y
  have hV (j : Fin n) : Continuous (fun w : I n → ℝ => (q w).1 j) := by
    refine continuous_pi fun a => Fin.addCases (fun l => ?_) (fun l => ?_) a
    · simp only [q, bodyDraw, Fin.append_left, Training.hid, Ops.linear_apply]
      exact (continuous_finsetSum _ fun k _ => (continuous_apply ((.inl (N.embed l, j, k) : I n))).mul_const _).mul_const _
    · simpa only [q, bodyDraw, Fin.append_right] using
        (continuous_apply ((.inr (.inr (.inl (l, j))) : I n)) :
          Continuous (fun w : I n → ℝ => w (.inr (.inr (.inl (l, j))))))
  have hW (u : Idx (M + 1) n) : Continuous (fun w : I n → ℝ => zeroExtend (q w).2 u) := by
    have hw : Continuous (fun w : I n → ℝ => fun m : Fin M => (q w).2 (m, u.2)) :=
      continuous_pi fun m => continuous_apply ((.inr (.inl (m, u.2)) : I n))
    exact (continuous_apply u.1).comp (Continuous.finSnoc (A := fun _ => ℝ) hw continuous_const)
  have moments (k : ℕ) (hk : k ≤ K)
      (hG : ∀ j : Fin n, Continuous (fun w : I n → ℝ => N.body.rows k c (q w) j)) :
      ∀ l ≤ k, Continuous (fun w : I n → ℝ => N.body.momentAt k c (q w) l) := by
    intro l
    induction l using Nat.strong_induction_on with
    | _ l ih =>
      intro hl
      have hm : Continuous (fun w : I n → ℝ => fun a : Fin l => N.body.momentAt k c (q w) a) :=
        continuous_pi fun a => ih a a.isLt (a.isLt.le.trans hl)
      have step : (fun w : I n → ℝ => N.body.momentAt k c (q w) l) = fun w =>
          (∑ j, N.body.ψ l (Fin.append c fun a : Fin l => N.body.momentAt k c (q w) a)
            (Fin.append ((q w).1 j) fun a : Fin l => N.body.rows k c (q w) j (Fin.castLE hl a))) / n :=
        funext fun w => (IV.momV_eq (ψ := fixed N.body.ψ c) (q w).1 (N.body.rows k c (q w)) l).trans (dif_pos hl)
      rw [step]
      refine (continuous_finsetSum _ fun j _ => ?_).div_const _
      have hg : Continuous (fun w : I n → ℝ => fun a : Fin l => N.body.rows k c (q w) j (Fin.castLE hl a)) :=
        continuous_pi fun a => (continuous_apply (Fin.castLE hl a)).comp (hG j)
      exact (gate_continuous (hN.momentGate l (hl.trans hk))).comp₂
        ((Fin.continuous_append 0 l).comp₂ (continuous_const (y := c)) hm)
        ((Fin.continuous_append (s + v) l).comp₂ (hV j) hg)
  have rows : ∀ k ≤ K, ∀ j : Fin n, Continuous (fun w : I n → ℝ => N.body.rows k c (q w) j) := by
    intro k
    induction k with
    | zero => exact fun _ _ => continuous_const
    | succ k ih =>
      intro hk i
      have hk' : k < K := Nat.lt_of_succ_le hk
      have hG := ih hk'.le
      have hm : Continuous (fun w : I n → ℝ => fun a : Fin k => N.body.momentAt k c (q w) a) :=
        continuous_pi fun a => moments k hk'.le hG a a.isLt.le
      have hx (j : Fin n) : Continuous (fun w : I n → ℝ =>
          IV.inpV N.body.σ (fixed N.body.input c) (fixed N.body.ψ c) (q w).1 (N.body.rows k c (q w)) j) :=
        continuous_const.mul ((gate_continuous (hN.inputGate k hk')).comp₂
          ((Fin.continuous_append 0 k).comp₂ (continuous_const (y := c)) hm)
          ((Fin.continuous_append (s + v) k).comp₂ (hV j) (hG j)))
      simp only [Program.rows, IV.gvarsV]
      refine Continuous.finSnoc (A := fun _ => ℝ) (hG i) ?_
      by_cases ht : N.body.tr k = true
      · simp only [if_pos ht, Ops.linearT_apply, blk]
        exact (continuous_finsetSum _ fun j _ => (hx j).mul (hW (N.body.matIndex k, j, i))).mul_const _
      · simp only [if_neg ht, Ops.linear_apply, blk]
        exact (continuous_finsetSum _ fun j _ => (hW (N.body.matIndex k, i, j)).mul (hx j)).mul_const _
  have hG := rows K le_rfl
  have hm : Continuous (fun w : I n → ℝ => fun a : Fin (K + 1) => N.body.momentAt K c (q w) a) :=
    continuous_pi fun a => moments K le_rfl hG a (Nat.lt_succ_iff.mp a.isLt)
  exact (gate_continuous hN.outputGate).comp₂
    ((Fin.continuous_append 0 (K + 1)).comp₂ (continuous_const (y := c)) hm)
    ((Fin.continuous_append (s + v) K).comp₂ (hV i) (hG i))

open scoped Matrix.Norms.L2Operator in
/-- Approximate the spectral inverse by continuous regularizations. -/
private theorem measurable_readout_inverse {Ω : Type*} [MeasurableSpace Ω]
    {R : Ω → Matrix (Fin b) (Fin b) ℝ} (hR : Measurable R) (hp : ∀ w, (R w).PosSemidef) :
    Measurable (fun w => cfc (·⁻¹ : ℝ → ℝ) (R w)) := by
  cases b with
  | zero =>
    have he : (fun w => cfc (·⁻¹ : ℝ → ℝ) (R w)) = fun _ => 0 := funext fun _ => Subsingleton.elim _ _
    rw [he]
    exact measurable_const
  | succ b =>
    let f (k : ℕ) (t : ℝ) := t / (t ^ 2 + 1 / ((k : ℝ) + 1))
    have hf (k : ℕ) : Continuous (f k) :=
      continuous_id.div (continuous_id.pow 2 |>.add continuous_const) (fun t => by
        change t ^ 2 + 1 / ((k : ℝ) + 1) ≠ 0
        positivity)
    have hpoint (t : ℝ) : Tendsto (fun k => f k t) atTop (𝓝 (t⁻¹)) := by
      by_cases ht : t = 0
      · simpa [ht, f] using (tendsto_const_nhds : Tendsto (fun _ : ℕ => (0 : ℝ)) atTop (𝓝 0))
      · have hd : Tendsto (fun k : ℕ => t ^ 2 + 1 / ((k : ℝ) + 1)) atTop (𝓝 (t ^ 2 + 0)) :=
          tendsto_const_nhds.add tendsto_one_div_add_atTop_nhds_zero_nat
        have he : t / (t ^ 2 + 0) = t⁻¹ := by field_simp [ht] <;> ring
        rw [← he]
        exact tendsto_const_nhds.div hd (by simpa only [add_zero] using pow_ne_zero 2 ht)
    let S : Set (Matrix (Fin (b + 1)) (Fin (b + 1)) ℝ) := {A | A.PosSemidef}
    have hc (k : ℕ) : ContinuousOn (cfc (f k)) S := by
      refine ContinuousOn.cfc (s := fun A => Metric.closedBall 0 (‖A‖ + 1)) (f k)
        (fun _ _ => isCompact_closedBall _ _) continuousOn_id ?_ (fun A hA => ?_)
        (fun _ _ => (hf k).continuousOn)
      · intro A _
        have hmargin : ‖A‖ < ‖A‖ + 1 := by linarith
        have hnear : ∀ᶠ B in 𝓝 A, ‖B‖ < ‖A‖ + 1 :=
          (isOpen_lt continuous_norm continuous_const).mem_nhds hmargin
        filter_upwards [hnear.filter_mono nhdsWithin_le_nhds] with B hB
        intro t ht
        simpa only [Metric.mem_closedBall, dist_zero_right] using
          (spectrum.norm_le_norm_of_mem ht).trans hB.le
      · exact (show A.PosSemidef from hA).isHermitian
    refine measurable_of_tendsto_metrizable (f := fun k w => cfc (f k) (R w)) ?_ ?_
    · intro k
      exact (continuousOn_iff_continuous_domRestrict.mp (hc k)).measurable.comp (hR.subtype_mk (h := hp))
    · refine tendsto_pi_nhds.2 fun w => tendsto_cfc_fun ?_ (Eventually.of_forall fun k => (hf k).continuousOn)
      rw [Metric.tendstoUniformlyOn_iff]
      intro ε hε
      rw [Filter.eventually_all_finite (Matrix.finite_spectrum (R w))]
      intro t _
      simpa only [dist_comm] using Metric.tendsto_nhds.mp (hpoint t) ε hε

/-- The polar factor lifts the batch draw, and the complementary projection erases the old readout. -/
private theorem readout_projection {n : ℕ} (A : Matrix (Fin b) (Fin n) ℝ) :
    let R := CFC.sqrt (A * Aᵀ)
    let B := Aᵀ * cfc (·⁻¹ : ℝ → ℝ) R
    let P := B * Bᵀ
    A * B = R ∧ A * (1 - P) = 0 ∧ Pᵀ = P ∧ P * P = P := by
  dsimp only
  let R := CFC.sqrt (A * Aᵀ)
  let U := cfc (·⁻¹ : ℝ → ℝ) R
  let B := Aᵀ * U
  let P := B * Bᵀ
  change A * B = R ∧ A * (1 - P) = 0 ∧ Pᵀ = P ∧ P * P = P
  have hR : IsSelfAdjoint R := (Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg _)).isHermitian
  have hRt : Rᵀ = R := by
    rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
    exact hR.star_eq
  have hUt : Uᵀ = U := by
    rw [← Matrix.conjTranspose_eq_transpose_of_trivial]
    exact (IsSelfAdjoint.cfc (f := (·⁻¹ : ℝ → ℝ)) (a := R)).star_eq
  have hR2 : R * R = A * Aᵀ := by
    have h := CLT.sqrt_mul_transpose (Blocks.posSemidef_mul_transpose A)
    change R * Rᵀ = A * Aᵀ at h
    rwa [hRt] at h
  have hRU : R * U = U * R := (hR.commute_cfc (Commute.refl R) (·⁻¹ : ℝ → ℝ)).eq.symm
  have hRUR : R * U * R = R := VardimReal.mul_cfc_inv_mul R hR
  have hURU : U * R * U = U := calc
    U * R * U = R * (U * U) := by rw [← Matrix.mul_assoc, hRU]
    _ = U := (VardimReal.cfc_inv_eq_mul R hR).symm
  have hBt : Bᵀ = U * A := by simp only [B, Matrix.transpose_mul, Matrix.transpose_transpose, hUt]
  have hAB : A * B = R := calc
    A * B = (A * Aᵀ) * U := (Matrix.mul_assoc _ _ _).symm
    _ = R * (R * U) := by rw [← hR2, Matrix.mul_assoc]
    _ = R * (U * R) := congrArg (R * ·) hRU
    _ = R * U * R := (Matrix.mul_assoc _ _ _).symm
    _ = R := hRUR
  let D := (1 - R * U) * A
  have hDA : D * Aᵀ = 0 := calc
    D * Aᵀ = (1 - R * U) * (A * Aᵀ) := Matrix.mul_assoc _ _ _
    _ = ((1 - R * U) * R) * R := by rw [← hR2, Matrix.mul_assoc]
    _ = 0 := by rw [sub_mul, one_mul, hRUR, sub_self, zero_mul]
  have hDD : D * Dᵀ = 0 := calc
    D * Dᵀ = (D * Aᵀ) * (1 - R * U)ᵀ := by
      rw [show Dᵀ = Aᵀ * (1 - R * U)ᵀ from Matrix.transpose_mul _ _]
      exact (Matrix.mul_assoc _ _ _).symm
    _ = 0 := by rw [hDA, zero_mul]
  have hD : D = 0 := Matrix.trace_mul_conjTranspose_self_eq_zero_iff.mp (by
    simp only [Matrix.conjTranspose_eq_transpose_of_trivial, hDD, Matrix.trace_zero])
  have hBtB : Bᵀ * B = R * U := calc
    Bᵀ * B = U * ((A * Aᵀ) * U) := by
      rw [hBt]
      simp only [B, Matrix.mul_assoc]
    _ = (U * R) * (R * U) := by
      rw [← hR2]
      simp only [Matrix.mul_assoc]
    _ = (U * R * U) * R := by
      rw [hRU]
      simp only [Matrix.mul_assoc]
    _ = R * U := by rw [hURU, hRU]
  have hQB : (R * U) * Bᵀ = Bᵀ := by
    rw [hBt, ← Matrix.mul_assoc, hRU, hURU]
  refine ⟨hAB, ?_, by simp only [P, Matrix.transpose_mul, Matrix.transpose_transpose], ?_⟩
  · calc
      A * (1 - P) = A - A * (B * Bᵀ) := by
        change A * (1 - B * Bᵀ) = _
        rw [Matrix.mul_sub, Matrix.mul_one]
      _ = A - R * (U * A) := by rw [← Matrix.mul_assoc A B Bᵀ, hAB, hBt]
      _ = D := by simp only [D, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_assoc]
      _ = 0 := hD
  · calc
      P * P = B * ((Bᵀ * B) * Bᵀ) := by simp only [P, Matrix.mul_assoc]
      _ = P := by rw [hBtB, hQB]

/-- Entrywise measurability of a matrix product. -/
private theorem measurable_matrix_mul {α : Type*} [MeasurableSpace α] {p q r : ℕ}
    {f : α → Matrix (Fin p) (Fin q) ℝ} {g : α → Matrix (Fin q) (Fin r) ℝ}
    (hf : Measurable f) (hg : Measurable g) : Measurable fun a => f a * g a :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => by
    simp only [Matrix.mul_apply]
    exact Finset.measurable_sum _ fun k _ =>
      ((measurable_pi_apply k).comp ((measurable_pi_apply i).comp hf)).mul
        ((measurable_pi_apply j).comp ((measurable_pi_apply k).comp hg))

/-- Entrywise measurability of the complement of a matrix. -/
private theorem measurable_one_sub {α : Type*} [MeasurableSpace α] {p : ℕ}
    {f : α → Matrix (Fin p) (Fin p) ℝ} (hf : Measurable f) :
    Measurable fun a => (1 : Matrix (Fin p) (Fin p) ℝ) - f a :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
    (measurable_const (a := (1 : Matrix (Fin p) (Fin p) ℝ) i j)).sub
      ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp hf))

/-- Lift a shared batch innovation to full raw Gaussian weights, even at a singular feature Gram. -/
theorem coupled_initial_readout (hN : N.Regular) (n : ℕ) :
    ∃ lift : ((I n → ℝ) × (Fin b → ℝ)) → I n → ℝ,
      MeasurePreserving lift ((stdG (I n)).prod (stdPi b)) (stdG (I n)) ∧
      ∀ p a, output N (lift p) (x a) = (CFC.sqrt (featureGram N x p.1) *ᵥ p.2) a := by
  let J := (Fin e × Fin n × Fin d) ⊕ (Idx M n ⊕ (Fin v × Fin n))
  let index : J ⊕ Fin n ≃ I n :=
    (Equiv.sumAssoc _ _ _).trans (Equiv.sumCongr (Equiv.refl _) (Equiv.sumAssoc _ _ _))
  let split : (I n → ℝ) ≃ᵐ (J → ℝ) × (Fin n → ℝ) :=
    (MeasurableEquiv.piCongrLeft (π := fun _ : I n => ℝ) index).symm.trans
      (MeasurableEquiv.sumPiEquivProdPi (fun _ : J ⊕ Fin n => ℝ))
  have hsplit : MeasurePreserving split (stdG (I n)) ((stdG J).prod (stdPi n)) :=
    (measurePreserving_sumPiEquivProdPi (fun _ : J ⊕ Fin n => gaussianReal 0 1)).comp
      (measurePreserving_piCongrLeft (fun _ : I n => gaussianReal 0 1) index).symm
  have hkeep (u : J → ℝ) (r : Fin n → ℝ) (j : J) : split.symm (u, r) (index (.inl j)) = u j :=
    congrArg (fun p => p.1 j) (split.apply_symm_apply (u, r))
  have hreader (u : J → ℝ) (r : Fin n → ℝ) (i : Fin n) :
      split.symm (u, r) (.inr (.inr (.inr i))) = r i :=
    congrArg (fun p => p.2 i) (split.apply_symm_apply (u, r))
  have hbody (u : J → ℝ) (r : Fin n → ℝ) (y : Input s d) :
      bodyDraw N (split.symm (u, r)) y = bodyDraw N (split.symm (u, 0)) y := by
    have h (j : J) : split.symm (u, r) (index (.inl j)) = split.symm (u, 0) (index (.inl j)) :=
      (hkeep u r j).trans (hkeep u 0 j).symm
    have hE (p : Fin e × Fin n × Fin d) := h (.inl p)
    have hM (p : Idx M n) := h (.inr (.inl p))
    have hV (p : Fin v × Fin n) := h (.inr (.inr p))
    simp only [bodyDraw, show ∀ p, split.symm (u, r) (.inl p) = split.symm (u, 0) (.inl p) from hE,
      show ∀ p, split.symm (u, r) (.inr (.inl p)) = split.symm (u, 0) (.inr (.inl p)) from hM,
      show ∀ p, split.symm (u, r) (.inr (.inr (.inl p))) = split.symm (u, 0) (.inr (.inr (.inl p))) from hV]
  let A := fun u : J → ℝ => Matrix.of fun a : Fin b => fun i : Fin n =>
    feature N (split.symm (u, 0)) (x a) i / Real.sqrt n
  have hA (u : J → ℝ) (r : Fin n → ℝ) (a : Fin b) (i : Fin n) :
      A u a i = feature N (split.symm (u, r)) (x a) i / Real.sqrt n := by
    simp only [A, Matrix.of_apply, feature, hbody u r (x a)]
  have hGram (u : J → ℝ) (r : Fin n → ℝ) : featureGram N x (split.symm (u, r)) = A u * (A u)ᵀ := by
    ext a a'
    simp only [featureGram, CLT.gram, Matrix.of_apply, Matrix.mul_apply, Matrix.transpose_apply, hA u r,
      div_mul_div_comm, Real.mul_self_sqrt (Nat.cast_nonneg n), Finset.sum_div]
  have hout (u : J → ℝ) (r : Fin n → ℝ) (a : Fin b) :
      output N (split.symm (u, r)) (x a) = (A u *ᵥ r) a := by
    simp only [output, CLT.readout, hreader, Matrix.mulVec, dotProduct, Finset.sum_div, hA u r]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have hAm : Measurable A := measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun i =>
    ((feature_continuous N hN (x a) i).measurable.comp
      (split.symm.measurable.comp (measurable_id.prodMk measurable_const))).div_const _
  have htr {p q : ℕ} : Continuous (fun H : Matrix (Fin p) (Fin q) ℝ => Hᵀ) :=
    continuous_pi fun j => continuous_pi fun i => (continuous_apply j).comp (continuous_apply i)
  let R := fun u => CFC.sqrt (A u * (A u)ᵀ)
  let U := fun u => cfc (·⁻¹ : ℝ → ℝ) (R u)
  let B := fun u => (A u)ᵀ * U u
  let P := fun u => B u * (B u)ᵀ
  have hR : Measurable R := by
    have hs : Measurable (CFC.sqrt : Matrix (Fin b) (Fin b) ℝ → Matrix (Fin b) (Fin b) ℝ) := by
      open scoped Matrix.Norms.L2Operator in exact CFC.measurable_sqrt
    exact hs.comp ((continuous_id.matrix_mul htr).measurable.comp hAm)
  have hU : Measurable U := measurable_readout_inverse hR (fun u =>
    Matrix.nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg (A u * (A u)ᵀ)))
  have hB : Measurable B := measurable_matrix_mul (htr.measurable.comp hAm) hU
  have hP : Measurable P := (continuous_id.matrix_mul htr).measurable.comp hB
  -- Project the independent reader in the complementary space [T:1170-1174], with v̄ in place of the printed v.
  let F := fun (u : J → ℝ) (p : (Fin n → ℝ) × (Fin b → ℝ)) => (1 - P u) *ᵥ p.1 + B u *ᵥ p.2
  have hF : Measurable (fun p : (J → ℝ) × ((Fin n → ℝ) × (Fin b → ℝ)) => F p.1 p.2) :=
    ((continuous_fst.matrix_mulVec continuous_snd).measurable.comp
      (((measurable_one_sub hP).comp measurable_fst).prodMk (measurable_fst.comp measurable_snd))).add
    ((continuous_fst.matrix_mulVec continuous_snd).measurable.comp
      ((hB.comp measurable_fst).prodMk (measurable_snd.comp measurable_snd)))
  have hparts (u : J → ℝ) :
      A u * B u = R u ∧ A u * (1 - P u) = 0 ∧ (P u)ᵀ = P u ∧ P u * P u = P u := readout_projection (A u)
  have hFu (u : J → ℝ) : Measurable (F u) := Measurable.of_uncurry_left (f := F) (x := u) hF
  have hfiber (u : J → ℝ) : ((stdPi n).prod (stdPi b)).map (F u) = stdPi n := by
    obtain ⟨_, _, hsym, hidem⟩ := hparts u
    let H := Matrix.fromCols (1 - P u) (B u)
    have hcov : H * Hᵀ = 1 := calc
      H * Hᵀ = (1 - P u) * (1 - P u) + P u := by
        simp only [H, Matrix.transpose_fromCols, Matrix.fromCols_mul_fromRows,
          Matrix.transpose_sub, Matrix.transpose_one, hsym]
        rfl
      _ = 1 := by rw [sub_mul, one_mul, mul_sub, mul_one, hidem, sub_self, sub_zero, sub_add_cancel]
    have hs : MeasurePreserving (MeasurableEquiv.sumPiEquivProdPi (fun _ : Fin n ⊕ Fin b => ℝ))
        (stdG (Fin n ⊕ Fin b)) ((stdPi n).prod (stdPi b)) :=
      measurePreserving_sumPiEquivProdPi (fun _ : Fin n ⊕ Fin b => gaussianReal 0 1)
    calc
      ((stdPi n).prod (stdPi b)).map (F u) = (stdG (Fin n ⊕ Fin b)).map (fun z => H *ᵥ z) := by
        rw [← hs.map_eq, Measure.map_map (hFu u) hs.measurable]
        congr 1
        funext z
        exact (Matrix.fromCols_mulVec (1 - P u) (B u) z).symm
      _ = stdPi n := by
        have h : (stdG (Fin n ⊕ Fin b)).map (fun z => H *ᵥ z) = stdG (Fin n) := by
          simpa only [Matrix.one_mulVec, Measure.map_id'] using
            Blocks.map_rows_eq H (1 : Matrix (Fin n) (Fin n) ℝ) (by
              simpa only [Matrix.transpose_one, Matrix.mul_one] using hcov)
        exact h
  let T := fun p : (J → ℝ) × ((Fin n → ℝ) × (Fin b → ℝ)) => (p.1, F p.1 p.2)
  have hT : MeasurePreserving T ((stdG J).prod ((stdPi n).prod (stdPi b))) ((stdG J).prod (stdPi n)) := by
    refine ⟨measurable_fst.prodMk hF, ?_⟩
    calc
      _ = ((stdG J).prod (stdPi n)).map id := by
        refine Programs.map_prod_congr _ _ _ (measurable_fst.prodMk hF) measurable_id fun u => ?_
        let g := fun r : Fin n → ℝ => (u, r)
        have hg : Measurable g := measurable_const.prodMk measurable_id
        change ((stdPi n).prod (stdPi b)).map (g ∘ F u) = (stdPi n).map g
        rw [← Measure.map_map hg (hFu u), hfiber u]
      _ = _ := by rw [Measure.map_id]
  let lift := fun p : (I n → ℝ) × (Fin b → ℝ) =>
    split.symm ((split p.1).1, F (split p.1).1 ((split p.1).2, p.2))
  refine ⟨lift, ?_, ?_⟩
  · exact (MeasurePreserving.symm split hsplit).comp (hT.comp
      ((measurePreserving_prodAssoc (stdG J) (stdPi n) (stdPi b)).comp (hsplit.prod (MeasurePreserving.id _))))
  · intro p a
    let u := (split p.1).1
    let r := (split p.1).2
    have hg := hGram u r
    change featureGram N x (split.symm (split p.1)) = A u * (A u)ᵀ at hg
    rw [split.symm_apply_apply] at hg
    obtain ⟨hlift, herase, _, _⟩ := hparts u
    change output N (split.symm (u, F u (r, p.2))) (x a) = _
    rw [hout, hg]
    change (A u *ᵥ ((1 - P u) *ᵥ r + B u *ᵥ p.2)) a = (R u *ᵥ p.2) a
    rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, herase, hlift, Matrix.zero_mulVec, zero_add]

/-- The finite lifts use one batch Gaussian on the whole width sequence [T:1159-1185]. -/
theorem initial_readout_ae (hN : N.Regular) {G : Matrix (Fin b) (Fin b) ℝ}
    (hG : G.PosSemidef) (h : ∀ a a', AtWidths (fun _ w => featureGram N x w a a') (G a a')) :
    ∃ u : ∀ n, Ξ → I n → ℝ, (∀ n, MeasurePreserving (u n) ν₀ (stdG (I n))) ∧
      ∀ᵐ ω ∂ν₀, ∀ a, Tendsto (fun n => output N (u n ω) (x a)) atTop (𝓝 ((CFC.sqrt G *ᵥ ω.2) a)) := by
  choose lift hlaw hread using coupled_initial_readout N x hN
  let pair := fun (n : ℕ) (ω : Ξ) => (ω.1 n, ω.2)
  have hp (n : ℕ) : MeasurePreserving (pair n) ν₀ ((stdG (I n)).prod (stdPi b)) :=
    (measurePreserving_eval_infinitePi (fun m => stdG (I m)) n).prod (MeasurePreserving.id (stdPi b))
  have hraw (n : ℕ) : MeasurePreserving (fun ω : Ξ => ω.1 n) ν₀ (stdG (I n)) :=
    measurePreserving_fst.comp (hp n)
  refine ⟨fun n ω => lift n (pair n ω), fun n => (hlaw n).comp (hp n), ?_⟩
  have hcov := ae_all_iff.2 fun a : Fin b => ae_all_iff.2 fun a' : Fin b =>
    ProgramsAS.ae_tendsto_of_summable (h a a') ν₀ (fun n ω => ω.1 n)
      (fun n => (hraw n).measurable) (fun n => (hraw n).map_eq)
  filter_upwards [hcov] with ω hω
  have hmat : Tendsto (fun n => featureGram N x (ω.1 n)) atTop (𝓝 G) :=
    tendsto_pi_nhds.2 fun a => tendsto_pi_nhds.2 fun a' => hω a a'
  have hs := (CLT.continuousOn_sqrt_matrix G hG).tendsto.comp (tendsto_nhdsWithin_iff.mpr
    ⟨hmat, Filter.Eventually.of_forall fun n => CLT.gram_posSemidef n (fun a => feature N (ω.1 n) (x a))⟩)
  intro a
  have hc : Continuous (fun S : Matrix (Fin b) (Fin b) ℝ => (S *ᵥ ω.2) a) :=
    (continuous_apply a).comp (continuous_id.matrix_mulVec continuous_const)
  exact (hc.continuousAt.tendsto.comp hs).congr' (Filter.Eventually.of_forall fun n => (hread n (pair n ω) a).symm)

/-- TP2b [T:593-602,1159-1185] on any given coupling on which the initial outputs converge jointly a.s. -/
theorem training_on_coupling (hN : N.Regular) {Θ : Matrix (Fin b) (Fin b) ℝ}
    (ht : ∀ a a', AtWidths (fun _ w => initNTK N w (x a) (x a')) (Θ a a')) {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (u : ∀ n, Ω → I n → ℝ) (hu : ∀ n, MeasurePreserving (u n) ν (stdG (I n)))
    (z : Ω → Fin b → ℝ) (h₀ : ∀ᵐ ω ∂ν, ∀ a, Tendsto (fun n => output N (u n ω) (x a)) atTop (𝓝 (z ω a))) :
    ∀ᵐ ω ∂ν, ∀ (sample : ℕ → Fin b) (slope : ℕ → ℝ → ℝ), (∀ t, Continuous (slope t)) →
      ∀ t a, Tendsto (fun n => output N (iterate N (u n ω) (x ∘ sample) slope t) (x a))
      atTop (𝓝 (kernelIterate Θ sample slope (z ω) t a)) := by
  have hk := ae_all_iff.2 fun a : Fin b => ae_all_iff.2 fun a' : Fin b =>
    ProgramsAS.ae_tendsto_of_summable (ht a a') ν u
      (fun n => (hu n).measurable) (fun n => (hu n).map_eq)
  filter_upwards [h₀, hk, gradient_ball_limit N x hN ν u hu] with ω hω hK hs
  intro sample slope hc
  exact sgd_path_limit N x hN (fun n => u n ω) (z ω) Θ hω hK hs sample slope hc

/-- Sufficient-regularity TP2b dynamics on a coupling for one finite set containing every training input. -/
theorem ntk_training_dynamics (hN : N.Regular) :
    ∃ G Θ : Matrix (Fin b) (Fin b) ℝ, InitialLimits N x G Θ ∧
      ∃ u : ∀ n, Ξ → I n → ℝ, (∀ n, MeasurePreserving (u n) ν₀ (stdG (I n))) ∧
        ∀ᵐ ω ∂ν₀, ∀ (sample : ℕ → Fin b) (loss : ℕ → ℝ → ℝ), (∀ t, ContDiff ℝ 1 (loss t)) →
          ∀ t a, Tendsto
            (fun n => output N (iterate N (u n ω) (x ∘ sample) (fun j => deriv (loss j)) t) (x a))
            atTop (𝓝 (kernelIterate Θ sample (fun j => deriv (loss j)) (CFC.sqrt G *ᵥ ω.2) t a)) := by
  obtain ⟨G, hG, hg⟩ := initial_feature_limit N x hN
  obtain ⟨Θ, hΘ, ht⟩ := initial_tangent_limit N x hN
  have hi : InitialLimits N x G Θ := ⟨hG, hΘ, hg, ht⟩
  obtain ⟨u, hu, h₀⟩ := initial_readout_ae N x hN hG hg
  refine ⟨G, Θ, hi, u, hu, ?_⟩
  filter_upwards [training_on_coupling N x hN ht ν₀ u hu (fun ω => CFC.sqrt G *ᵥ ω.2) h₀] with ω hω
  intro sample loss hc
  exact hω sample (fun t => deriv (loss t)) (fun t => (hc t).continuous_deriv_one)

theorem output_measurable (hN : N.Regular) (y : Input s d) (n : ℕ) :
    Measurable (fun w : I n → ℝ => output N w y) := by
  unfold output CLT.readout
  exact ((continuous_finsetSum _ fun i _ => (continuous_apply (.inr (.inr (.inr i)))).mul
    (feature_continuous N hN y i)).div_const _).measurable

theorem trajectory_measurable (hN : N.Regular) (sample : ℕ → Fin b) (slope : ℕ → ℝ → ℝ)
    (n T : ℕ) (hm : ∀ t < T, Measurable (slope t)) :
    Measurable (fun w : I n → ℝ => fun t : Fin (T + 1) => fun a : Fin b =>
      output N (iterate N w (x ∘ sample) slope t) (x a)) := by
  have hdir (y : Input s d) (j : I n) : Measurable (fun w : I n → ℝ => direction N w y j) := by
    by_cases hj : trainable N j = true
    · simpa only [direction, hj, if_true, NTK.gradient] using
        measurable_fderiv_apply_const ℝ (fun w : I n → ℝ => output N w y) (Pi.single j 1)
    · simp only [direction, hj, if_false]
      exact measurable_const
  have hiter : ∀ t ≤ T, Measurable (fun w : I n → ℝ => iterate N w (x ∘ sample) slope t) := by
    intro t
    induction t with
    | zero => exact fun _ => measurable_id
    | succ t ih =>
      intro ht
      have ht' : t < T := Nat.lt_of_succ_le ht
      have hprev := ih ht'.le
      have hstep := (hm t ht').comp ((output_measurable N hN (x (sample t)) n).comp hprev)
      exact measurable_pi_iff.2 fun j => ((measurable_pi_apply j).comp hprev).sub
        (hstep.mul ((hdir (x (sample t)) j).comp hprev))
  exact measurable_pi_iff.2 fun t => measurable_pi_iff.2 fun a =>
    (output_measurable N hN (x a) n).comp (hiter t (Nat.lt_succ_iff.mp t.isLt))

/-- Sufficient-regularity finite trajectory law for TP2b `thm:main` [T:593-602]. -/
theorem ntk_trajectory_in_distribution (hN : N.Regular) :
    ∃ G Θ : Matrix (Fin b) (Fin b) ℝ, InitialLimits N x G Θ ∧
      ∀ (sample : ℕ → Fin b) (loss : ℕ → ℝ → ℝ),
        (∀ t, ContDiff ℝ 1 (loss t)) → ∀ T : ℕ,
        TendstoInDistribution
          (fun n (w : I n → ℝ) (t : Fin (T + 1)) a =>
            output N (iterate N w (x ∘ sample) (fun j => deriv (loss j)) t) (x a))
          atTop (fun (ω : Ξ) (t : Fin (T + 1)) => kernelIterate Θ sample (fun j => deriv (loss j)) (CFC.sqrt G *ᵥ ω.2) t)
          (fun n => stdG (I n)) ν₀ := by
  obtain ⟨G, Θ, hi, u, hu, ht⟩ := ntk_training_dynamics N x hN
  refine ⟨G, Θ, hi, ?_⟩
  intro sample loss hc T
  let slope := fun j => deriv (loss j)
  let Y := fun n (w : I n → ℝ) (t : Fin (T + 1)) a => output N (iterate N w (x ∘ sample) slope t) (x a)
  have hY (n : ℕ) : Measurable (Y n) := trajectory_measurable N x hN sample slope n T
    (fun j _ => (hc j).continuous_deriv_one.measurable)
  have hpath := ht.mono fun ω hω => hω sample loss hc
  have hlim : ∀ᵐ ω ∂ν₀, Tendsto (fun n => Y n (u n ω)) atTop
      (𝓝 (fun t : Fin (T + 1) => kernelIterate Θ sample slope (CFC.sqrt G *ᵥ ω.2) t)) := by
    filter_upwards [hpath] with ω hω
    exact tendsto_pi_nhds.2 fun t => tendsto_pi_nhds.2 fun a => hω t a
  have hm (n : ℕ) : AEMeasurable (Y n ∘ u n) ν₀ := ((hY n).comp (hu n).measurable).aemeasurable
  have hZ := aemeasurable_of_tendsto_metrizable_ae atTop hm hlim
  exact CLT.tendstoInDistribution_of_map_eq (tendstoInDistribution_of_ae_tendsto hm hZ hlim)
    (fun n => (hY n).aemeasurable) (fun n => by
      change (stdG (I n)).map (Y n) = (ν₀).map (Y n ∘ u n)
      rw [← Measure.map_map (hY n) (hu n).measurable, (hu n).map_eq])

end TensorEngine.TPCor.TP2b
