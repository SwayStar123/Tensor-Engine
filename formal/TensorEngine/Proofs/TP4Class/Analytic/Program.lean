import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Plumbing
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Tactic.Linarith

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter Matrix MeasureTheory Programs Programs.NoRank.Initial
open scoped MatrixOrder Topology

variable {k d : ℕ}

inductive Register (d : ℕ) where
  | scale (exponent : ℝ) (nonnegative : 0 ≤ exponent)
  | initial (ξ : Input d)

def Register.value (N : Network k d) : Register d → Statistic k d
  | .scale e _ => fun n _ => widthScale n e
  | .initial ξ => initialLogit N ξ

/-- An exact NETSOR⊤⁺ readout, with only width powers and untrained logits as external scalars. -/
def Represented (N : Network k d) (s : Statistic k d) : Prop :=
  ∃ (m K : ℕ) (a : Fin m → Register d) (P : Program k (d + 1) m) (o : Readout m (d + 1) K),
    (∀ j, Joint (P.input j)) ∧ (∀ j, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) ∧ o.Regular ∧
    ∀ n, 0 < n → ∀ z, s n z = P.eval o (fun i => (a i).value N n z) z

def prefixRate (p : AbcParam (k + 1)) (l : Layer k) : ℝ :=
  (Finset.univ.filter (· ≤ l)).inf' ⟨l, by simp⟩ p.layerR

def normalized (s : Statistic k d) (e : ℝ) : Statistic k d :=
  fun n z => s n z / widthScale n e

abbrev Rows (k d : ℕ) := (n : ℕ) → Draw k d n → Fin n → ℝ

def EncodedRows (N : Network k d) (v : Rows k d) : Prop :=
  ∃ (m K : ℕ) (a : Fin m → Register d) (P : Program k (d + 1) m) (f : Test m (d + 1) K),
    (∀ j, Joint (P.input j)) ∧ (∀ j, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) ∧ Joint f ∧
    ∀ n, 0 < n → ∀ z i, let c := fun j => (a j).value N n z
      v n z i = f (Fin.append c (fun j : Fin (K+1) => P.momentAt K c z j.val))
        (Fin.append (z.1 i) (P.rows K c z i))

variable (N : Network k d)

/-- Concatenate two finite programs with shared matrices and take a product Moment [TP4:1424–1440]. -/
theorem encode_row_gram (v w : Rows k d) (hv : EncodedRows N v) (hw : EncodedRows N w) :
    Represented N (fun _ z => Programs.Training.gram (v _ z) (w _ z)) := by
  sorry

structure ForwardEncoding (N : Network k d) (u : Routine d) (t : ℕ) : Prop where
  feature : ∀ (l : Layer k) (ξ : Input d), EncodedRows N (fun _ z i => (state N u t z).x N.act ξ l i)
  changeRow : ∀ (kind : Feature) (l : Layer k) (ξ : Input d), EncodedRows N (fun n z i =>
    change N kind u t l ξ z i / widthScale n (prefixRate N.param l))
  readout : EncodedRows N (fun n z i => ((state N u t z).readout i - (initWeights N.param z).readout i) /
    widthScale n (N.param.stepCost (Fin.last _)))

def BackEncoding (N : Network k d) (u : Routine d) (t : ℕ) : Prop :=
  ∀ (l : Layer k) (ξ : Input d), EncodedRows N (fun n z i => (state N u t z).back N.act ξ l i /
    widthScale n (min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))))

/-- The input rows and fresh forward matrices start the time induction [MP:305–309]. -/
theorem encode_initial_forward (hφ : Smooth N.act) (hp : N.param.InitStable) (u : Routine d) :
    ForwardEncoding N u 0 := by
  sorry

/-- Expand all past outer products against the new forward inputs [MP:415–469, 493–509]. -/
theorem encode_next_forward (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (past : ∀ j, j ≤ t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    ForwardEncoding N u (t + 1) := by
  sorry

/-- Transposed propagation uses the current forward rows and only earlier SGD updates [MP:469–495]. -/
theorem encode_backward (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (now : ForwardEncoding N u t) (past : ∀ j, j < t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    BackEncoding N u t := by
  sorry

theorem encode_stage (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ) :
    ForwardEncoding N u t ∧ BackEncoding N u t := by
  induction t using Nat.strong_induction_on with
  | _ t past =>
    have now : ForwardEncoding N u t := by
      cases t with
      | zero => exact encode_initial_forward N hφ hp.1 u
      | succ t => exact encode_next_forward N hφ hp u t (fun j hj => past j (Nat.lt_succ_of_le hj))
    exact ⟨now, encode_backward N hφ hp u t now past⟩

/-- thm:initstable [MP:251–282], retaining the expectation in eq:initstable. -/
theorem initial_iff [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) :
    InitialStable N ↔ N.param.InitStable := by
  sorry

/-- The first preactivation reads the input columns and later ones read the last matrix result. -/
private def initPreRow (ξ : Input d) : (j : ℕ) → (Fin (d + 1 + j) → ℝ) → ℝ
  | 0 => Training.hrow ξ
  | j + 1 => fun u => u (Fin.natAdd (d + 1) (Fin.last j))

/-- The untrained body uses each hidden matrix once in forward orientation. -/
private def initProgram (ξ : Input d) : Program k (d + 1) 0 where
  mat j := if hj : j < k then some ⟨j, hj⟩ else none
  tr _ := false
  σ _ := 1
  φ j _ u := N.act (initPreRow ξ j u)
  ψ _ _ _ := 0

/-- Precomposition by the coordinates read in the untrained body preserves PL regularity. -/
private theorem initPreRow_pl (ξ : Input d) (a j : ℕ) :
    GenX.Plx (fun u : Fin (a + (d + 1 + j)) → ℝ =>
      initPreRow ξ j (fun i => u (Fin.natAdd a i))) := by
  cases j with
  | zero =>
      change GenX.Plx (fun u : Fin (a + (d + 1)) → ℝ =>
        (∑ j : Fin d, u (Fin.natAdd a j.castSucc) * ξ j) * (1 / Real.sqrt d))
      refine LocPL.mul (LocPL.finset_sum
        (F := fun (j : Fin d) (_ : ℝ) (u : Fin (a + (d + 1)) → ℝ) =>
          u (Fin.natAdd a j.castSucc) * ξ j) _ fun j _ => ?_) (GenX.plx_const _)
      exact LocPL.mul (GenX.plx_coord _) (GenX.plx_const _)
  | succ j => exact GenX.plx_coord _

/-- The fresh-matrix instructions compute the actual hidden preactivations. -/
private theorem initProgram_pre (hi : N.param.InitStable) (ξ : Input d) {n : ℕ}
    (z : Draw k d n) (l : Layer k) (i : Fin n) :
    let c : Fin 0 → ℝ := Fin.elim0
    initPreRow ξ l.val (Fin.append (z.1 i) ((initProgram N ξ).rows l.val c z i)) =
      (initWeights N.param z).h N.act ξ l i := by
  induction l using Fin.induction generalizing i with
  | zero =>
      have h := hi.1 (0 : Layer k)
      change N.param.initCost 0 = (1 - AbcParam.firstIndicator (0 : Layer k)) / 2 at h
      rw [show (1 - AbcParam.firstIndicator (0 : Layer k)) / 2 = 0 by
        norm_num [AbcParam.firstIndicator]] at h
      have hcols (u : Fin (d + 1) → ℝ) (v : Fin 0 → ℝ) : Fin.append u v = u := by
        funext j
        exact Fin.append_left u v j
      simp only [Fin.val_zero, initPreRow, Training.hrow, hcols, Weights.h, Fin.induction_zero,
        Training.hid, Ops.linear_apply, initWeights, h, widthScale, neg_zero, Real.rpow_zero,
        one_mul, Training.Ue]
  | succ j ih =>
      have h := hi.1 j.succ
      rw [show (1 - AbcParam.firstIndicator j.succ) / 2 = (1 / 2 : ℝ) by
        simp [AbcParam.firstIndicator, Fin.val_succ]] at h
      have hr : widthScale n (1 / 2) = 1 / Real.sqrt n := by
        rw [widthScale, Real.rpow_neg (by positivity), Real.sqrt_eq_rpow]
        exact (one_div _).symm
      simp only [Fin.val_succ, initPreRow, Fin.append_right, Program.rows, IV.gvarsV, Fin.snoc_last,
        initProgram, Bool.false_eq_true, if_false, Program.matIndex, dif_pos j.isLt,
        Program.input, IV.inpV, fixed, one_mul, Weights.h, Fin.induction_succ, initWeights, h,
        hr, Ops.linear_apply, blk, zeroExtend, Fin.snoc_castSucc, mul_one]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun v _ => ?_
      have hv := ih v
      change initPreRow ξ j.val (Fin.append (z.1 v)
        ((initProgram N ξ).rows j.val Fin.elim0 z v)) = _ at hv
      change blk z.2 j i v *
        N.act (initPreRow ξ j.val (Fin.append (z.1 v) ((initProgram N ξ).rows j.val Fin.elim0 z v))) *
          (1 / Real.sqrt n) =
        (1 / Real.sqrt n) * blk z.2 j i v * N.act ((initWeights N.param z).h N.act ξ j.castSucc v)
      rw [hv]
      ring

/-- The untrained body's final empirical feature energy has a finite almost-sure limit. -/
private theorem initFeatureEnergy (hφ : Smooth N.act) (hi : N.param.InitStable) (ξ : Input d) :
    ∃ a, AtLimit (fun _ z => Training.gram
      ((initWeights N.param z).x N.act ξ (Fin.last k))
      ((initWeights N.param z).x N.act ξ (Fin.last k))) a := by
  obtain ⟨C, m, hact⟩ := hφ.2 N.act (by simp)
  let P := initProgram N ξ
  let c : Fin 0 → ℝ := Fin.elim0
  let μ : Fin (d + 1) → ℝ := 0
  let S : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ := 1
  have hpl (a j : ℕ) : GenX.Plx (fun u : Fin (a + (d + 1 + j)) → ℝ =>
      N.act (initPreRow ξ j (fun i => u (Fin.natAdd a i)))) := by
    exact LocPL.comp_pl hact (F := fun _ (_ : ℝ) u =>
      initPreRow ξ j (fun i => u (Fin.natAdd a i))) (fun _ => initPreRow_pl ξ a j)
  have hP (j : ℕ) (hj : j < k) : Joint (P.input j) := by
    simpa only [P, initProgram, Program.input, dif_pos hj, Joint, stacked] using
      (hpl (0 + j) j).pl
  have hψ (j : ℕ) : Joint (P.ψ j) ∨ ParameterOnly (P.ψ j) :=
    Or.inr ⟨fun _ => 0, continuous_const, fun _ _ => rfl⟩
  let o : Readout 0 (d + 1) k :=
    .test (fun _ u => N.act (initPreRow ξ k u) ^ 2)
  have ho : o.Regular := by
    change Joint (fun (_ : Fin (0 + (k + 1)) → ℝ) (u : Fin (d + 1 + k) → ℝ) =>
      N.act (initPreRow ξ k u) ^ 2)
    exact (GenX.plx_sq (hpl (0 + (k + 1)) k)).pl
  have hQ : GaussianDraws (fun _ => widthLaw k d) μ S (fun n z => z n) := by
    refine ⟨Matrix.PosSemidef.one, fun n => measurable_pi_apply n, fun n => ?_⟩
    rw [show widthLaw k d = Measure.infinitePi (drawLaw k d) from rfl,
      Measure.infinitePi_map_eval]
    have hrow : IV.ivRow μ S = stdPi (d + 1) := by
      rw [IV.ivRow_eq]
      have hid : (fun u : Fin (d + 1) → ℝ => μ + CFC.sqrt S *ᵥ u) = id := by
        funext u
        simp [μ, S, CFC.sqrt_one]
      rw [hid, Measure.map_id]
    simp only [drawLaw, Limits.weightLaw, IV.ivLaw, hrow, stdPi]
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  refine ⟨P.limit μ S o c, ?_⟩
  filter_upwards [master_initial_ae P μ S hP (fun j _ => hψ j) (widthLaw k d)
    (fun n z => z n) hQ (fun _ _ => c) c (ae_of_all _ fun _ => tendsto_const_nhds) o ho] with z hz
  refine hz.congr' (Eventually.of_forall fun n => ?_)
  change (∑ i, N.act (initPreRow ξ k (Fin.append ((z n).1 i) (P.rows k c (z n) i))) ^ 2) / n =
    Training.gram ((initWeights N.param (z n)).x N.act ξ (Fin.last k))
      ((initWeights N.param (z n)).x N.act ξ (Fin.last k))
  unfold Training.gram
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [show initPreRow ξ k (Fin.append ((z n).1 i) (P.rows k c (z n) i)) =
      (initWeights N.param (z n)).h N.act ξ (Fin.last k) i from
    initProgram_pre N hi ξ (z n) (Fin.last k) i]
  exact pow_two _

/-- A fixed positive width power eventually dominates a standard Gaussian on each path. -/
private theorem gaussianPowerTail {e : ℝ} (he : 0 < e) :
    Rate.SummableRate (fun n : ℕ => ProbabilityTheory.gaussianReal 0 1 {g | (n : ℝ) ^ e < |g|}) := by
  obtain ⟨m, hm⟩ := exists_nat_gt (2 / e)
  have hm' : (2 : ℝ) ≤ e * (m : ℝ) := by
    have h := (div_lt_iff₀ he).1 hm
    simpa only [mul_comm] using h.le
  let f : ℝ → ℝ := fun x => |x| ^ m
  let C : ℝ := ∫ x, f x ∂ProbabilityTheory.gaussianReal 0 1
  have hi : Integrable f (ProbabilityTheory.gaussianReal 0 1) :=
    Limits.integrable_abs_pow_gaussian m 1
  apply Rate.rateIdeal_summableRate.ofReal_inv_sq (C := C) (fun _ => prob_le_one)
  intro n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast (Nat.succ_le_of_lt hn)
  have hn2 : (0 : ℝ) < (n : ℝ) ^ 2 := by positivity
  have hpow : (n : ℝ) ^ 2 ≤ ((n : ℝ) ^ e) ^ m := by
    calc
      (n : ℝ) ^ 2 = (n : ℝ) ^ (2 : ℝ) := (Real.rpow_natCast _ _).symm
      _ ≤ (n : ℝ) ^ (e * (m : ℝ)) := Real.rpow_le_rpow_of_exponent_le hn1 hm'
      _ = ((n : ℝ) ^ e) ^ m := by rw [Real.rpow_mul hn'.le, Real.rpow_natCast]
  refine (measure_mono (t := {x | ENNReal.ofReal ((n : ℝ) ^ 2) ≤ ENNReal.ofReal (f x)}) ?_).trans ?_
  · intro x hx
    exact ENNReal.ofReal_le_ofReal (hpow.trans
      (pow_le_pow_left₀ (Real.rpow_nonneg hn'.le _) (le_of_lt hx) m))
  · have hmeas : AEMeasurable (fun x => ENNReal.ofReal (f x)) (ProbabilityTheory.gaussianReal 0 1) := by
      dsimp [f]
      fun_prop
    have h := meas_ge_le_lintegral_div hmeas (ENNReal.ofReal_pos.2 hn2).ne' ENNReal.ofReal_ne_top
    rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun x => by dsimp [f]; positivity),
      ← ENNReal.ofReal_div_of_pos hn2] at h
    exact h

/-- The initialized body depends only on the input columns and hidden matrices. -/
private theorem initFeature_snoc {n : ℕ} (ξ : Input d) (E : Fin n → Fin d → ℝ)
    (v : Fin n → ℝ) (W : Idx k n → ℝ) :
    (initWeights N.param (snocCol (E, v), W)).x N.act ξ =
      (initWeights N.param (snocCol (E, fun _ => 0), W)).x N.act ξ := by
  have hEq : ∀ l,
      (initWeights N.param (snocCol (E, v), W)).h N.act ξ l =
        (initWeights N.param (snocCol (E, fun _ => 0), W)).h N.act ξ l := by
    intro l
    induction l using Fin.induction with
    | zero =>
        simp only [Weights.h, Fin.induction_zero, initWeights, Training.Ue, snocCol,
          Fin.snoc_castSucc]
    | succ j ih =>
        simp only [Weights.h, Fin.induction_succ, initWeights] at ih ⊢
        rw [ih]
  funext l i
  exact congrArg (fun a : Fin n → ℝ => N.act (a i)) (hEq l)

/-- Fixed-width features are continuous in the Gaussian arrays. -/
private theorem continuous_initFeature (hφ : Smooth N.act) (ξ : Input d) (n : ℕ) (l : Layer k) (i : Fin n) :
    Continuous (fun z : Draw k d n => (initWeights N.param z).x N.act ξ l i) := by
  have h (l : Layer k) : ∀ i : Fin n,
      Continuous (fun z : Draw k d n => (initWeights N.param z).h N.act ξ l i) := by
    induction l using Fin.induction with
    | zero =>
        intro i
        simp only [Weights.h, Fin.induction_zero, Training.hid, Ops.linear_apply, initWeights, Training.Ue]
        fun_prop
    | succ j ih =>
        intro i
        simp only [Weights.h, Fin.induction_succ, Ops.linear_apply, initWeights]
        refine (continuous_finset_sum _ fun v _ => ?_).mul continuous_const
        have hW : Continuous (fun z : Draw k d n =>
            widthScale n (N.param.initCost j.succ.castSucc) * blk z.2 j i v) := by
          unfold blk
          fun_prop
        exact hW.mul (hφ.1.continuous.comp (ih v))
  exact hφ.1.continuous.comp (h l i)

/-- The readout tail conditional on the initialized body is a one-dimensional normal tail. -/
private theorem initReadout_tail (hφ : Smooth N.act) (ξ : Input d) {n : ℕ} (hn : 0 < n)
    (e : ℝ) :
    let s := N.param.initCost (Fin.last (k + 1))
    drawLaw k d n {z | widthScale n (s - e) *
      Real.sqrt (∑ i, ((initWeights N.param z).x N.act ξ (Fin.last k) i) ^ 2) <
      |initialLogit N ξ n z|}
      ≤ ProbabilityTheory.gaussianReal 0 1 {g | (n : ℝ) ^ e < |g|} := by
  let μ := Limits.weightLaw n d
  let ν := matsLaw k n
  let γ := stdPi n
  let s := N.param.initCost (Fin.last (k + 1))
  let v (z : Draw k d n) := (initWeights N.param z).x N.act ξ (Fin.last k)
  let B : Set (Draw k d n) :=
    {z | widthScale n (s - e) * Real.sqrt (∑ i, (v z i) ^ 2) < |initialLogit N ξ n z|}
  let join (p : ((Fin n → Fin d → ℝ) × (Idx k n → ℝ)) × (Fin n → ℝ)) : Draw k d n :=
    (snocCol (p.1.1, p.2), p.1.2)
  have hjoin : MeasurePreserving join ((μ.prod ν).prod γ) (drawLaw k d n) := by
    have ha := measurePreserving_prodAssoc μ ν γ
    have hb := (MeasurePreserving.id μ).prod (Measure.measurePreserving_swap (μ := ν) (ν := γ))
    have hc := (measurePreserving_prodAssoc μ γ ν).symm MeasurableEquiv.prodAssoc
    exact ((measurePreserving_snocCol n d).prod (MeasurePreserving.id ν)).comp (hc.comp (hb.comp ha))
  have hV (i : Fin n) : Measurable (fun z => v z i) :=
    (continuous_initFeature N hφ ξ n (Fin.last k) i).measurable
  have hlog : ∀ z, initialLogit N ξ n z = (∑ i, Training.ve z.1 i * v z i) * widthScale n s := by
    intro z
    simp only [initialLogit, Weights.f, Ops.linear_apply, mul_one]
    change (∑ i, (widthScale n s * Training.ve z.1 i) * v z i) = _
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have hv (i : Fin n) : Measurable (fun z : Draw k d n => Training.ve z.1 i) := by
    unfold Training.ve
    fun_prop
  have hlogm : Measurable (fun z => initialLogit N ξ n z) := by
    simp_rw [hlog]
    exact (Finset.measurable_sum _ fun i _ => (hv i).mul (hV i)).mul_const _
  have hB : MeasurableSet B :=
    measurableSet_lt ((Real.continuous_sqrt.measurable.comp
      (Finset.measurable_sum _ fun i _ => (hV i).pow_const 2)).const_mul _) hlogm.abs
  change drawLaw k d n B ≤ _
  rw [← hjoin.map_eq, Measure.map_apply hjoin.measurable hB, Measure.prod_apply (hjoin.measurable hB)]
  refine (lintegral_mono (g := fun _ =>
    ProbabilityTheory.gaussianReal 0 1 {g | (n : ℝ) ^ e < |g|}) fun p => ?_).trans_eq (by simp)
  let a := v (snocCol (p.1, fun _ => 0), p.2)
  let A := Real.sqrt (∑ i, a i ^ 2)
  let F (u : Fin n → ℝ) := (∑ i, u i * a i) * widthScale n s
  let T : Set ℝ := {y | widthScale n (s - e) * A < |y|}
  have hslice : Prod.mk p ⁻¹' (join ⁻¹' B) = F ⁻¹' T := by
    ext u
    have hv : v (join (p, u)) = a := congrFun (initFeature_snoc N ξ p.1 u p.2) (Fin.last k)
    change (widthScale n (s - e) * Real.sqrt (∑ i, (v (join (p, u)) i) ^ 2) <
      |initialLogit N ξ n (join (p, u))|) ↔ widthScale n (s - e) * A < |F u|
    rw [hlog, hv]
    simp only [join, Training.ve, snocCol, Fin.snoc_last, A, F]
  have hT : MeasurableSet T := measurableSet_lt measurable_const continuous_abs.measurable
  have hF : Measurable F := by unfold F; fun_prop
  rw [hslice, ← Measure.map_apply hF hT]
  have hmap : γ.map F = ProbabilityTheory.gaussianReal 0
      (widthScale n s ^ 2 * ∑ i, a i ^ 2).toNNReal :=
    Limits.map_row_gaussian (widthScale n s) a
  rw [hmap, Limits.gaussianReal_eq_map_sqrt, Measure.map_apply (by fun_prop) hT]
  apply measure_mono
  intro g hg
  have hS : 0 ≤ ∑ i, a i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hs0 : 0 < widthScale n s := Real.rpow_pos_of_pos hn' _
  have hroot : (NNReal.sqrt (widthScale n s ^ 2 * ∑ i, a i ^ 2).toNNReal : ℝ) =
      widthScale n s * A := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hS),
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hs0.le]
  have hscale : widthScale n (s - e) = widthScale n s * (n : ℝ) ^ e := by
    simp only [widthScale]
    rw [← Real.rpow_add hn']
    congr 1
    ring
  change widthScale n (s - e) * A < |(NNReal.sqrt
      (widthScale n s ^ 2 * ∑ i, a i ^ 2).toNNReal : ℝ) * g| at hg
  rw [hroot, abs_mul, abs_of_nonneg (mul_nonneg hs0.le (Real.sqrt_nonneg _)), hscale,
    mul_right_comm (widthScale n s) ((n : ℝ) ^ e) A] at hg
  exact lt_of_mul_lt_mul_left hg (mul_nonneg hs0.le (Real.sqrt_nonneg _))

/-- The untrained logit is a vanishing initial scalar on the open readout face [MP:382–384]. -/
theorem initial_zero (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) : AtLimit (initialLogit N ξ) 0 := by
  let s := N.param.initCost (Fin.last (k + 1))
  let e : ℝ := (s - 1 / 2) / 2
  have he : 0 < e := by dsimp [e, s]; linarith
  let Q : Statistic k d := fun n z => Training.gram
    ((initWeights N.param z).x N.act ξ (Fin.last k))
    ((initWeights N.param z).x N.act ξ (Fin.last k))
  let B (n : ℕ) : Set (Draw k d n) :=
    {z | widthScale n (s - e) *
      Real.sqrt (∑ i, ((initWeights N.param z).x N.act ξ (Fin.last k) i) ^ 2) <
      |initialLogit N ξ n z|}
  have hB : Rate.SummableRate (fun n => drawLaw k d n (B n)) :=
    Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one)
      ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => initReadout_tail N hφ ξ hn e)
      (gaussianPowerTail he)
  have ht := ProgramsAS.ae_eventually_of_summable hB (widthLaw k d)
    (fun n (z : Samples k d) => z n) (fun n => measurable_pi_apply n)
    (fun n => Measure.infinitePi_map_eval (drawLaw k d) n)
  obtain ⟨a, ha⟩ := initFeatureEnergy N hφ hi ξ
  change ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => Q n (z n)) atTop (𝓝 a) at ha
  change ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => initialLogit N ξ n (z n)) atTop (𝓝 0)
  filter_upwards [ht, ha] with z hz hq
  have hscale : Tendsto (fun n => widthScale n e) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop he).comp tendsto_natCast_atTop_atTop
  have hbound : Tendsto (fun n => widthScale n e * Real.sqrt (Q n (z n))) atTop (𝓝 0) := by
    simpa only [zero_mul] using hscale.mul (Real.continuous_sqrt.continuousAt.tendsto.comp hq)
  apply tendsto_iff_norm_sub_tendsto_zero.2
  simp only [sub_zero, Real.norm_eq_abs]
  refine squeeze_zero' (Eventually.of_forall fun _ => abs_nonneg _) ?_ hbound
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hnot hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  let v := (initWeights N.param (z n)).x N.act ξ (Fin.last k)
  have hsum : (n : ℝ) * Q n (z n) = ∑ i, v i ^ 2 := by
    change (n : ℝ) * ((∑ i, v i * v i) / n) = ∑ i, v i ^ 2
    simp only [pow_two]
    field_simp [ne_of_gt hn']
  have hw : widthScale n (s - e) * Real.sqrt n = widthScale n e := by
    simp only [widthScale, Real.sqrt_eq_rpow]
    rw [← Real.rpow_add hn']
    congr 1
    dsimp [e]
    ring
  change ¬ (widthScale n (s - e) * Real.sqrt (∑ i, v i ^ 2) <
    |initialLogit N ξ n (z n)|) at hnot
  apply (le_of_not_gt hnot).trans_eq
  rw [← hsum, Real.sqrt_mul hn'.le, ← mul_assoc, hw]

/-- Apply master_initial_ae to the actual Gaussian draw [TP4:1536–1549, MP:510–517]. -/
theorem represented_limit (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (s : Statistic k d) (he : Represented N s) :
    ∃ a, AtLimit s a := by
  sorry

/-- Squared normalized lifetime (pre)feature displacement, eq:Zzt [MP:415–509, 612–618]. -/
theorem encode_hidden_change (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (kind : Feature) (l : Layer k) (ξ : Input d) :
    Represented N (normalized (fun _ z => (Soundness.rms (change N kind u t l ξ z)) ^ 2)
      (2 * prefixRate N.param l)) := by
  sorry

/-- The two empirical readouts in eq:delflimit after their separate width scalings [MP:498–509, 593–604]. -/
theorem encode_readout_terms (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (ξ : Input d) :
    Represented N (normalized (fun _ z =>
      readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ) (N.param.stepCost (Fin.last _) - 1)) ∧
    Represented N (normalized (fun _ z =>
      readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ)
      (N.param.initCost (Fin.last _) + N.param.r - 1)) := by
  sorry

theorem executed_bounds (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hs : 1/2 < N.param.initCost (Fin.last _))
    (u : Routine d) (t : ℕ) (ξ : Input d) :
    (∀ kind l, StarUpper N (fun _ z => Soundness.rms (change N kind u t l ξ z))) ∧
      StarUpper N (logits N u t ξ) := by
  sorry

/-- TP4 Thm 3.3 sufficiency on independent widths, prop:pseudostable=>stable [MP:606–611]. -/
theorem stable_of_conditions [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) : Stable N :=
  ⟨(initial_iff N hφ hne).2 hp.1, executed_bounds N hφ hp hs⟩

/-- The strict output facets kill both lifetime logit terms [MP:598–604]. -/
theorem trivial_of_strict_facets (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (ho : ¬ N.param.ReadoutTight) : Trivial N := by
  sorry

/-- A positive prefix rate freezes each (pre)feature and its Gram [MP:612–618, eq:Zzt]. -/
theorem fixes_of_prefix_pos (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (l : Layer k) (hl : 0 < prefixRate N.param l) :
    ∀ kind o, Fixes N kind o l := by
  sorry

/-- With vanishing initial logits every trained logit has a deterministic limit [MP:382–384, 593–597]. -/
theorem deterministic_logit (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (u : Routine d) (t : ℕ) (ξ : Input d) :
    ∃ a, AtLimit (logits N u t ξ) a := by
  sorry

/-- TP4 thm:main (4), including the deterministic trained logits [MP:172–175, 593–597]. -/
theorem deterministic_of_zero_r (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : N.param.r = 0) :
    (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧
    ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a := by
  have hs : 1 / 2 < N.param.initCost (Fin.last _) := by
    linarith [initCost_of_r_zero hp.2.2 hr]
  exact ⟨initial_zero N hφ hp.1 hs, deterministic_logit N hφ hp hs⟩

end TensorEngine.TP4Class.Analytic
