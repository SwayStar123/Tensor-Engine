/- Moments of the G-vars of a general NETSOR⊤ program, bounded in probability (round 4, degree ≥ 2).

   `gvar_mom_bdd`: the 2r-th empirical moment of g^k is bounded in probability when the Gram entry ⟨x^k, x^k⟩ and the
   moments of the opposite-class directions are (exact resampling law, `Moments/Det.lean`, independence of the fresh
   Gaussian column from the earlier directions). `gsDir_mom_bdd`: the directions' moments are bounded when the
   inputs' moments and the inverse pivots are. -/
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.StableDegree.Moments.Det

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

/-! ### Flatness of the directions from bounded inverse pivots (G2) -/

/-- **G2.** The 2r-th moments of the Gram-Schmidt directions of one class are bounded in probability when the
    inputs' moments (and norms) and the inverse pivots are. Lean's 0⁻¹ = 0 covers an executed zero pivot. -/
theorem gsDir_mom_bdd {M N : ℕ} {x : ∀ n, (Idx M n → ℝ) → ℕ → Fin n → ℝ} (cl : ℕ → Fin N) (t r : ℕ)
    (hin : ∀ u ≤ t, cl u = cl t → Stab.BddInProb (fun n Ws => mom (2 * r) (x n Ws u)) ∧
      Stab.BddInProb (fun n Ws => ip (x n Ws u) (x n Ws u)))
    (hpiv : ∀ u ≤ t, cl u = cl t → Stab.BddInProb fun n Ws => (gsNrm cl (x n Ws) u)⁻¹) :
    Stab.BddInProb fun n Ws => mom (2 * r) (gsDir cl (x n Ws) t) := by
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (tight_const 1).mono (Eventually.of_forall fun n Ws => mom_zero_exp_le _)
  revert hin hpiv
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hin hpiv
  have hsum : Tight (fun n => matsLaw M n) fun n Ws => ∑ s ∈ range t,
      if cl s = cl t then ip (x n Ws t) (x n Ws t) ^ r * mom (2 * r) (gsDir cl (x n Ws) s) else 0 := by
    refine Tight.sum _ fun s hs => ?_
    by_cases hm : cl s = cl t
    · simp only [hm, ite_true]
      have hst : s < t := mem_range.1 hs
      exact ((hin t le_rfl rfl).2.pow (fun n Ws => ip_self_nonneg _) r).mul
        (ih s hst (fun u hu hu' => hin u (hu.trans hst.le) (hu'.trans hm))
          (fun u hu hu' => hpiv u (hu.trans hst.le) (hu'.trans hm))) (fun n Ws => mom_nonneg _ _)
    · simp only [hm, ite_false]
      exact tight_const 0
  have hnn : ∀ n Ws, 0 ≤ mom (2 * r) (x n Ws t) + ∑ s ∈ range t,
      if cl s = cl t then ip (x n Ws t) (x n Ws t) ^ r * mom (2 * r) (gsDir cl (x n Ws) s) else 0 :=
    fun n Ws => add_nonneg (mom_nonneg _ _) (sum_nonneg fun s _ => by
      split_ifs
      · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (mom_nonneg _ _)
      · exact le_rfl)
  refine Tight.mono (Eventually.of_forall fun n Ws => mom_gsDir_le cl (x n Ws) t hr)
    (((hpiv t le_rfl rfl).pow
      (fun n Ws => inv_nonneg.2 (Real.sqrt_nonneg _)) (2 * r)).mul
      ((tight_const (((t : ℝ) + 1) ^ (2 * r))).mul ((hin t le_rfl rfl).1.add hsum)
        hnn)
      fun n Ws => mul_nonneg (by positivity) (hnn n Ws))

/-! ### Transport to the resampled program and the Gaussian columns -/

/-- The first c columns of an n × m array. -/
def firstCols {n c m : ℕ} (h : c ≤ m) (E : Fin n → Fin m → ℝ) : Fin n → Fin c → ℝ :=
  fun i b => E i (Fin.castLE h b)

lemma measurable_mom {Ω : Type*} [MeasurableSpace Ω] {n : ℕ} (q : ℕ) {v : Ω → Fin n → ℝ} (hv : Measurable v) :
    Measurable fun ω => mom q (v ω) :=
  (Finset.measurable_sum _ fun i _ => (((measurable_pi_apply i).comp hv).abs).pow_const q).div_const _

section Transport

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) {X : GenX.InMap} (hX : GenX.Meas X)
include hX

/-- Exact resampling transports tightness of a measurable functional of the answers. -/
lemma tight_ansR_iff {m : ℕ} {f : ∀ n, (Fin n → Fin m → ℝ) → ℝ} (hf : ∀ n, Measurable (f n)) :
    Tight (fun n => matsLaw M n) (fun n Ws => f n (GenX.ansR mat tr X m Ws)) ↔
      Tight (fun n => Limits.weightLaw n m) (fun n E => f n (GenX.ansS mat tr X m E)) := by
  have hlaw : ∀ n, (matsLaw M n).map (GenX.ansR mat tr X (n := n) m)
      = (Limits.weightLaw n m).map (GenX.ansS mat tr X m) := by
    intro n
    have h := congrArg (Measure.map Prod.fst) (GenX.resampleGen_joint mat tr X hX (n := n) m)
    rw [Measure.map_map measurable_fst (GenX.measurable_jointR mat tr X hX m),
      Measure.map_map measurable_fst (GenX.measurable_jointS mat tr X hX m)] at h
    have e : Prod.fst ∘ GenX.jointS mat tr X (M := M) (n := n) m = GenX.ansS mat tr X m ∘ Prod.fst := rfl
    rwa [e, ← Measure.map_map (GenX.measurable_ansS mat tr X hX m) measurable_fst, Measure.map_fst_prod,
      measure_univ, one_smul] at h
  have key : ∀ n (B : ℝ), matsLaw M n {Ws | B < f n (GenX.ansR mat tr X m Ws)}
      = Limits.weightLaw n m {E | B < f n (GenX.ansS mat tr X m E)} := by
    intro n B
    have hS : MeasurableSet {A : Fin n → Fin m → ℝ | B < f n A} := measurableSet_lt measurable_const (hf n)
    rw [show {Ws | B < f n (GenX.ansR mat tr X m Ws)} = GenX.ansR mat tr X m ⁻¹' {A | B < f n A} from rfl,
      show {E | B < f n (GenX.ansS mat tr X m E)} = GenX.ansS mat tr X m ⁻¹' {A | B < f n A} from rfl,
      ← Measure.map_apply (GenX.measurable_ansR mat tr X hX m) hS,
      ← Measure.map_apply (GenX.measurable_ansS mat tr X hX m) hS, hlaw n]
  simp only [Tight, key]

/-- Exact resampling transports tightness of a measurable functional of the G-vars. -/
lemma tight_gvarsT_iff {m : ℕ} {f : ∀ n, (Fin n → Fin m → ℝ) → ℝ} (hf : ∀ n, Measurable (f n)) :
    Tight (fun n => matsLaw M n) (fun n Ws => f n (GenX.gvarsT mat tr X n m Ws)) ↔
      Tight (fun n => Limits.weightLaw n m) (fun n E => f n (GenX.resGen mat tr X m E)) := by
  simp only [fun n Ws => (GenX.gvarsT_eq_Fprog mat tr X (n := n) Ws m).1]
  exact tight_ansR_iff mat tr hX fun n => (hf n).comp (GenX.measurable_Fprog mat tr X hX m)

end Transport

lemma measurable_firstCols {n c m : ℕ} (h : c ≤ m) : Measurable (firstCols (n := n) h) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun _ => (measurable_pi_apply _).comp (measurable_pi_apply i)

lemma measurable_lastCol (n s : ℕ) : Measurable (lastCol (n := n) (k := s)) :=
  measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)

@[simp] lemma lastCol_snocCol {n s : ℕ} (E : Fin n → Fin s → ℝ) (e : Fin n → ℝ) : lastCol (snocCol (E, e)) = e := by
  funext i
  simp [lastCol, snocCol]

lemma weightLaw_map_firstCols {n c m : ℕ} (h : c ≤ m) :
    (Limits.weightLaw n m).map (firstCols h) = Limits.weightLaw n c := by
  induction m, h using Nat.le_induction with
  | base => exact Measure.map_id
  | succ m h ih =>
      have e : firstCols (n := n) (h.trans (Nat.le_succ m)) = firstCols h ∘ initCol := rfl
      rw [e, ← Measure.map_map (measurable_firstCols h) (measurable_initCol n m), weightLaw_map_initCol, ih]

/-- A functional of the first c columns is tight under the width-m arrays if it is under the width-c arrays. -/
lemma tight_firstCols {c m : ℕ} (h : c ≤ m) {f : ∀ n, (Fin n → Fin c → ℝ) → ℝ} (hf : ∀ n, Measurable (f n))
    (hT : Tight (fun n => Limits.weightLaw n c) f) :
    Tight (fun n => Limits.weightLaw n m) fun n E => f n (firstCols h E) := by
  intro δ hδ
  obtain ⟨B, hB⟩ := hT δ hδ
  refine ⟨B, hB.mono fun n hn => le_of_eq_of_le ?_ hn⟩
  have hS : MeasurableSet {G : Fin n → Fin c → ℝ | B < f n G} := measurableSet_lt measurable_const (hf n)
  show Limits.weightLaw n m {E | B < f n (firstCols h E)} = Limits.weightLaw n c {G | B < f n G}
  rw [← weightLaw_map_firstCols h (n := n), Measure.map_apply (measurable_firstCols h) hS]
  rfl

/-- Markov: the 2r-th empirical moment of a column of an iid N(0, 1) array is tight. -/
lemma tight_mom_col (m : ℕ) (j : Fin m) (r : ℕ) :
    Tight (fun n => Limits.weightLaw n m) fun _ E => mom (2 * r) fun i => E i j := by
  set c : ℝ := ∫ x, |x| ^ (2 * r) ∂gaussianReal 0 1 with hc
  have hc0 : 0 ≤ c := integral_nonneg fun x => by positivity
  refine tight_of_tail fun ε hε => ⟨(c + 1) / ε, ?_⟩
  filter_upwards [eventually_gt_atTop 0] with n hn
  set μ := Limits.weightLaw n m with hμ
  have hmp : ∀ i : Fin n, MeasurePreserving (fun E : Fin n → Fin m → ℝ => E i j) μ (gaussianReal 0 1) := fun i =>
    (measurePreserving_eval (fun _ : Fin m => gaussianReal 0 1) j).comp
      (measurePreserving_eval (fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 1) i)
  have hint : ∀ i : Fin n, Integrable (fun E : Fin n → Fin m → ℝ => |E i j| ^ (2 * r)) μ := fun i =>
    (hmp i).integrable_comp_of_integrable (Limits.integrable_abs_pow_gaussian (2 * r) 1)
  have hI : ∀ i : Fin n, ∫ E, |E i j| ^ (2 * r) ∂μ = c := fun i => by
    rw [hc, ← (hmp i).map_eq, integral_map (hmp i).aemeasurable (by fun_prop)]
  have hf : Integrable (fun E : Fin n → Fin m → ℝ => mom (2 * r) fun i => E i j) μ :=
    (integrable_finsetSum _ fun i _ => hint i).div_const _
  have hfI : ∫ E, mom (2 * r) (fun i => E i j) ∂μ = c := by
    unfold mom
    rw [integral_div, integral_finsetSum _ fun i _ => hint i]
    simp only [hI, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hB : 0 < (c + 1) / ε := by positivity
  have hM := mul_meas_ge_le_integral_of_nonneg (μ := μ)
    (f := fun E : Fin n → Fin m → ℝ => mom (2 * r) fun i => E i j)
    (ae_of_all _ fun E => mom_nonneg _ (fun i => E i j)) hf ((c + 1) / ε)
  rw [hfI] at hM
  have hr : μ.real {E | (c + 1) / ε ≤ mom (2 * r) fun i => E i j} ≤ ε := by
    by_contra h
    push Not at h
    have := mul_lt_mul_of_pos_left h hB
    rw [div_mul_cancel₀ _ hε.ne'] at this
    linarith
  calc μ {E | (c + 1) / ε < mom (2 * r) fun i => E i j}
      ≤ μ {E | (c + 1) / ε ≤ mom (2 * r) fun i => E i j} :=
        measure_mono fun E (hE : (c + 1) / ε < mom (2 * r) fun i => E i j) => hE.le
    _ = ENNReal.ofReal (μ.real {E | (c + 1) / ε ≤ mom (2 * r) fun i => E i j}) :=
        (ofReal_measureReal (measure_ne_top μ _)).symm
    _ ≤ ENNReal.ofReal ε := ENNReal.ofReal_le_ofReal hr

/-- A fixed vector of squared norm ≤ 1 meets an iid N(0, 1) vector in a Gaussian-tailed variable. -/
lemma stdPi_dot_tail {n : ℕ} (v : Fin n → ℝ) (hv : ∑ i, v i * v i ≤ 1) {R : ℝ} (hR : 0 ≤ R) :
    stdPi n {e | R ≤ |dot v e|} ≤ 2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
  have hside : ∀ w : Fin n → ℝ, ∑ i, w i * w i ≤ 1 →
      stdPi n {e | R ≤ ∑ k, e k * w k} ≤ ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
    intro w hw
    have hm : Measurable fun e : Fin n → ℝ => ∑ k, e k * w k :=
      Finset.measurable_sum _ fun k _ => (measurable_pi_apply k).mul_const _
    have h2 : stdPi n {e | R ≤ ∑ k, e k * w k} = gaussianReal 0 (∑ k, w k ^ 2).toNNReal {x | R ≤ x} := by
      rw [← Stab.map_sum_gaussian w]
      exact (Measure.map_apply hm (measurableSet_Ici (a := R))).symm
    rw [h2]
    refine Stab.gaussian_tail ?_ hR
    rw [Real.coe_toNNReal']
    exact max_le (by simpa [sq] using hw) one_pos.le
  have hneg : ∑ i, (-v) i * (-v) i ≤ 1 := by simpa using hv
  refine (measure_mono (t := {e | R ≤ ∑ k, e k * v k} ∪ {e | R ≤ ∑ k, e k * (-v) k}) fun e he => ?_).trans
    ((measure_union_le _ _).trans ?_)
  · have he' : R ≤ |dot v e| := he
    rcases le_abs.1 he' with h | h
    · left
      simpa [dot, mul_comm] using h
    · right
      simpa [dot, mul_comm, Finset.sum_neg_distrib] using h
  · rw [two_mul]
    exact add_le_add (hside v hv) (hside (-v) hneg)

/-- G1a. A direction built from the first s columns of an iid array is nearly orthogonal to the next column:
    the inner product has a Gaussian tail. -/
lemma dot_indep_tail {n s : ℕ} {u : (Fin n → Fin s → ℝ) → Fin n → ℝ} (hu : Measurable u)
    (hu1 : ∀ E, ∑ i, u E i * u E i ≤ 1) {R : ℝ} (hR : 0 ≤ R) :
    Limits.weightLaw n (s + 1) {E | R ≤ |dot (u (initCol E)) (lastCol E)|}
      ≤ 2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2)) := by
  have hS : MeasurableSet {E : Fin n → Fin (s + 1) → ℝ | R ≤ |dot (u (initCol E)) (lastCol E)|} :=
    measurableSet_le measurable_const
      (GenX.measurable_dot_of (hu.comp (measurable_initCol n s)) (measurable_lastCol n s)).abs
  rw [weightLaw_eq_snocCol, Measure.map_apply (measurable_snocCol n s) hS,
    Measure.prod_apply ((measurable_snocCol n s) hS)]
  refine le_trans (lintegral_mono (g := fun _ => 2 * ENNReal.ofReal (Real.exp (-(R ^ 2) / 2))) fun E' => ?_) ?_
  · have e : Prod.mk E' ⁻¹' (snocCol ⁻¹' {E : Fin n → Fin (s + 1) → ℝ | R ≤ |dot (u (initCol E)) (lastCol E)|})
        = {e | R ≤ |dot (u E') e|} := by
      ext e
      simp
    rw [e]
    exact stdPi_dot_tail _ (hu1 E') hR
  · simp

lemma exp_tail_le {ε : ℝ} (hε : 0 < ε) : ∃ R : ℝ, 0 ≤ R ∧ 2 * Real.exp (-(R ^ 2) / 2) ≤ ε := by
  refine ⟨4 / ε + 1, by positivity, ?_⟩
  set R : ℝ := 4 / ε + 1 with hR
  have hR1 : 1 ≤ R := by
    have : 0 < 4 / ε := by positivity
    linarith
  have hεR : 4 ≤ ε * R ^ 2 := by
    have h1 : ε * R = 4 + ε := by
      rw [hR]
      field_simp
    nlinarith
  have hy : 0 < R ^ 2 / 2 := by positivity
  have h2 : Real.exp (-(R ^ 2) / 2) ≤ (R ^ 2 / 2)⁻¹ := by
    rw [show -(R ^ 2) / 2 = -(R ^ 2 / 2) by ring, Real.exp_neg]
    exact inv_anti₀ hy (by linarith [Real.add_one_le_exp (R ^ 2 / 2)])
  calc 2 * Real.exp (-(R ^ 2) / 2) ≤ 2 * (R ^ 2 / 2)⁻¹ := by linarith
    _ = 4 / R ^ 2 := by
        field_simp
        ring
    _ ≤ ε := by
        rw [div_le_iff₀ (by positivity)]
        linarith

section Struct

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) {X : GenX.InMap} (hX : GenX.Meas X) {n : ℕ}

include hX in
lemma measurable_qd_resGen (s t : ℕ) :
    Measurable fun F : Fin n → Fin s → ℝ => GenX.qd (cls mat tr) X (GenX.resGen mat tr X s F) t :=
  GenX.measurable_qd_of (cls mat tr) hX (GenX.measurable_resGen mat tr X hX s) t

include hX in
/-- G1a for the directions of the resampled program: the opposite-class direction t of stage s is nearly
    orthogonal to the fresh column s. -/
lemma tight_dot_atom (s t : ℕ) :
    Tight (fun n => Limits.weightLaw n (s + 1)) fun _ F =>
      (dot (GenX.qd (cls mat tr) X (GenX.resGen mat tr X s (initCol F)) t) (lastCol F)) ^ 2 := by
  refine tight_of_tail fun ε hε => ?_
  obtain ⟨R, hR0, hRε⟩ := exp_tail_le hε
  refine ⟨R ^ 2, Eventually.of_forall fun n => ?_⟩
  refine (measure_mono fun F (hF : R ^ 2 < (dot (GenX.qd (cls mat tr) X (GenX.resGen mat tr X s (initCol F)) t)
      (lastCol F)) ^ 2) => ?_).trans
    ((dot_indep_tail (measurable_qd_resGen mat tr hX s t) (fun G => sum_qd_sq_le mat tr X _ t) hR0).trans ?_)
  · show R ≤ |dot (GenX.qd (cls mat tr) X (GenX.resGen mat tr X s (initCol F)) t) (lastCol F)|
    exact (lt_of_pow_lt_pow_left₀ 2 (abs_nonneg _) (by rwa [sq_abs])).le
  · rw [← ENNReal.ofReal_ofNat 2, ← ENNReal.ofReal_mul (by norm_num)]
    exact ENNReal.ofReal_le_ofReal hRε

lemma resGen_succ {k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) :
    GenX.resGen mat tr X (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ) (GenX.resGen mat tr X k (initCol E) i)
      (GenX.newCoord mat tr X (GenX.resGen mat tr X k (initCol E))
        (GenX.colOf (GenX.ansS mat tr X (k + 1) E)) i) := by
  have h : GenX.ansS mat tr X (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ)
      (GenX.ansS mat tr X k (initCol E) i)
      (GenX.ansStepS mat tr X (GenX.Fprog mat tr X k (GenX.ansS mat tr X k (initCol E))) (lastCol E) i) := rfl
  unfold GenX.resGen
  conv_lhs => rw [h]
  rw [GenX.Fprog_snoc]
  rfl

lemma xin_resGen_succ {k a : ℕ} (ha : a ≤ k) (E : Fin n → Fin (k + 1) → ℝ) :
    GenX.xin X (GenX.resGen mat tr X (k + 1) E) a = GenX.xin X (GenX.resGen mat tr X k (initCol E)) a := by
  rw [resGen_succ]
  exact GenX.xin_snoc X _ _ ha

lemma gsDir_resGen_succ {k t : ℕ} (ht : t ≤ k) (E : Fin n → Fin (k + 1) → ℝ) :
    gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t
      = gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X k (initCol E))) t :=
  (gs_congr (cls mat tr) (x := GenX.xin X (GenX.resGen mat tr X (k + 1) E))
    (x' := GenX.xin X (GenX.resGen mat tr X k (initCol E))) t fun _ ha => xin_resGen_succ mat tr (ha.trans ht) E).1

/-- Column s of the resampled answers is the step-s answer of the stage-(s+1) prefix of E. -/
lemma colOf_ansS {s m : ℕ} (hs : s + 1 ≤ m) (E : Fin n → Fin m → ℝ) :
    GenX.colOf (GenX.ansS mat tr X m E) s = GenX.ansStepS mat tr X
      (GenX.resGen mat tr X s (initCol (firstCols hs E))) (lastCol (firstCols hs E)) := by
  induction m, hs using Nat.le_induction with
  | base =>
      funext i
      have h : GenX.ansS mat tr X (s + 1) E i = Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X s (initCol E) i)
          (GenX.ansStepS mat tr X (GenX.Fprog mat tr X s (GenX.ansS mat tr X s (initCol E))) (lastCol E) i) := rfl
      simp only [GenX.colOf, dite_eq_left (Nat.lt_succ_self s)]
      rw [h]
      exact Fin.snoc_last _ _
  | succ m hs ih =>
      have h : GenX.colOf (GenX.ansS mat tr X (m + 1) E) s = GenX.colOf (GenX.ansS mat tr X m (initCol E)) s := by
        funext i
        have h' : GenX.ansS mat tr X (m + 1) E i = Fin.snoc (α := fun _ => ℝ) (GenX.ansS mat tr X m (initCol E) i)
            (GenX.ansStepS mat tr X (GenX.Fprog mat tr X m (GenX.ansS mat tr X m (initCol E))) (lastCol E) i) := rfl
        have hsm : s < m := hs
        simp only [GenX.colOf, dite_eq_left hsm, dite_eq_left (Nat.lt_succ_of_lt hsm)]
        rw [h']
        exact Fin.snoc_castSucc (α := fun _ => ℝ) _ _ (⟨s, hsm⟩ : Fin m)
      rw [h]
      exact ih (initCol E)

lemma pow_div_le (x : ℝ) (n r : ℕ) : x ^ (2 * r) / n ≤ (x ^ 2) ^ r := by
  rw [pow_mul]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using pow_nonneg (sq_nonneg x) r
  · exact div_le_self (pow_nonneg (sq_nonneg x) r) (by exact_mod_cast hn)

include hX in
/-- The 2r-th moment of a resampled answer is tight. -/
lemma tight_mom_ans {m s : ℕ} (hs : s < m) {r : ℕ} (hr : 1 ≤ r) :
    Tight (fun n => Limits.weightLaw n m) fun _ E => mom (2 * r) (GenX.colOf (GenX.ansS mat tr X m E) s) := by
  have hatoms : Tight (fun n => Limits.weightLaw n m) fun n E => ((s : ℝ) + 1) ^ (2 * r) *
      (mom (2 * r) (lastCol (firstCols hs E)) + ∑ t ∈ range s, ((dot (GenX.qd (cls mat tr) X
        (GenX.resGen mat tr X s (initCol (firstCols hs E))) t) (lastCol (firstCols hs E))) ^ 2) ^ r) := by
    refine (tight_const _).mul ((tight_mom_col m ⟨s, hs⟩ r).add (Tight.sum _ fun t _ => ?_))
      (fun n E => add_nonneg (mom_nonneg _ _) (sum_nonneg fun t _ => pow_nonneg (sq_nonneg _) _))
    refine (tight_firstCols hs (f := fun n F => (dot (GenX.qd (cls mat tr) X
      (GenX.resGen mat tr X s (initCol F)) t) (lastCol F)) ^ 2) (fun n => ?_)
      (tight_dot_atom mat tr hX s t)).pow (fun n E => sq_nonneg _) r
    exact (GenX.measurable_dot_of ((measurable_qd_resGen mat tr hX s t).comp (measurable_initCol n s))
      (measurable_lastCol n s)).pow_const 2
  refine hatoms.mono (Eventually.of_forall fun n E => ?_)
  rw [colOf_ansS mat tr hs E]
  refine (mom_ansStepS_le mat tr X _ _ hr).trans ?_
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (sum_le_sum fun t _ => pow_div_le _ n r)) (by positivity)

end Struct

/-! ### Moments of the G-vars (G1) -/

section G1

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) {X : GenX.InMap} (hX : GenX.Meas X)

include hX in
/-- **G1.** In any program, the 2r-th empirical moment of the G-var g^k is bounded in probability when the Gram
    entry ⟨x^k, x^k⟩ and the 2r-th moments of the opposite-class Gram-Schmidt directions of the earlier inputs are.
    Resampling gives g^k = Σ_s L_ks (a_s + Σ_t ⟨a_t, q_s⟩ q_t) with a_s a projection of a fresh N(0, 1) column,
    so no pivot enters. -/
theorem gvar_mom_bdd {K k : ℕ} (hk : k < K) (r : ℕ)
    (hx : Stab.BddInProb fun n Ws => ip (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k)
      (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k))
    (hdir : ∀ t < k, cls mat tr t = oppClass mat tr k → Stab.BddInProb fun n Ws =>
      mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.gvarsT mat tr X n K Ws)) t)) :
    Stab.BddInProb fun n Ws => mom (2 * r) fun i => GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩ := by
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (tight_const 1).mono (Eventually.of_forall fun n Ws => mom_zero_exp_le _)
  have hk1 : k + 1 ≤ K := hk
  have hmx : ∀ a n, Measurable fun G : Fin n → Fin (k + 1) → ℝ => GenX.xin X G a :=
    fun a n => GenX.measurable_xin_of hX measurable_id a
  -- the stage-(k+1) functionals, transported to the resampled program
  have hxE : Tight (fun n => Limits.weightLaw n (k + 1)) fun n E =>
      ip (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) := by
    refine (tight_gvarsT_iff mat tr hX (f := fun n G => ip (GenX.xin X G k) (GenX.xin X G k))
      (fun n => measurable_ip (hmx k n) (hmx k n))).1 ?_
    refine Tight.mono (Eventually.of_forall fun n Ws => le_of_eq ?_) hx
    simp only [GenX.xin_gvarsT_stage mat tr X (Nat.le_succ k) hk1 Ws]
  have hdE : ∀ t < k, cls mat tr t = oppClass mat tr k → Tight (fun n => Limits.weightLaw n (k + 1)) fun n E =>
      mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) := by
    intro t ht hc
    refine (tight_gvarsT_iff mat tr hX (f := fun n G => mom (2 * r) (gsDir (cls mat tr) (GenX.xin X G) t))
      (fun n => measurable_mom _ (measurable_gsDir (cls mat tr) (hmx · n) t))).1 ?_
    refine Tight.mono (Eventually.of_forall fun n Ws => le_of_eq ?_) (hdir t ht hc)
    rw [(gs_congr (cls mat tr) (x := GenX.xin X (GenX.gvarsT mat tr X n K Ws))
      (x' := GenX.xin X (GenX.gvarsT mat tr X n (k + 1) Ws)) t fun a ha =>
        GenX.xin_gvarsT_stage mat tr X (by omega) hk1 Ws).1]
  -- the column k of the stage-(k+1) program
  have hfm : ∀ n, Measurable fun G : Fin n → Fin (k + 1) → ℝ => mom (2 * r) fun i => G i (Fin.last k) :=
    fun n => measurable_mom _ (measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i))
  have e1 : (fun (n : ℕ) (Ws : Idx M n → ℝ) => mom (2 * r) fun i => GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩)
      = fun n Ws => mom (2 * r) fun i => GenX.gvarsT mat tr X n (k + 1) Ws i (Fin.last k) := by
    funext n Ws
    congr 1
    funext i
    exact congrFun (congrFun (GenX.gvarsT_restrictD mat tr X hk1 Ws) i) (Fin.last k)
  rw [e1]
  refine (tight_gvarsT_iff mat tr hX (f := fun n G => mom (2 * r) fun i => G i (Fin.last k)) hfm).2 ?_
  -- the deterministic bound and its tight right-hand side
  have hans : ∀ s ≤ k, Tight (fun n => Limits.weightLaw n (k + 1)) fun _ E =>
      mom (2 * r) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) s) :=
    fun s hs => tight_mom_ans mat tr hX (Nat.lt_succ_of_le hs) hr
  have hBt : ∀ t ∈ range k, Tight (fun n => Limits.weightLaw n (k + 1)) fun n E =>
      if cls mat tr t = oppClass mat tr k then ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t)
        (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r * mom (2 * r)
          (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) else 0 := by
    intro t ht
    by_cases hc : cls mat tr t = oppClass mat tr k
    · simp only [hc, ite_true]
      exact ((hans t (mem_range.1 ht).le).mono (Eventually.of_forall fun n E => ip_pow_le_mom _ hr)).mul
        (hdE t (mem_range.1 ht) hc) (fun n E => mom_nonneg _ _)
    · simp only [hc, ite_false]
      exact tight_const 0
  refine Tight.mono (Y' := fun n E => ((k : ℝ) + 1) ^ (6 * r) *
      ip (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) (GenX.xin X (GenX.resGen mat tr X (k + 1) E) k) ^ r *
      (∑ s ∈ range (k + 1), mom (2 * r) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) s) +
        ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
          ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r *
            mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) else 0)) ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with n hn E
    have hcol : (fun i => GenX.resGen mat tr X (k + 1) E i (Fin.last k)) = GenX.newCoord mat tr X
        (GenX.resGen mat tr X k (initCol E)) (GenX.colOf (GenX.ansS mat tr X (k + 1) E)) := by
      funext i
      rw [resGen_succ]
      exact Fin.snoc_last _ _
    rw [hcol]
    refine (mom_newCoord_le mat tr X hn _ _ hr).trans (le_of_eq ?_)
    have hB : (∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
          ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r *
            mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X k (initCol E))) t) else 0)
        = ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then
          ip (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) (GenX.colOf (GenX.ansS mat tr X (k + 1) E) t) ^ r *
            mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.resGen mat tr X (k + 1) E)) t) else 0 :=
      sum_congr rfl fun t ht => by rw [gsDir_resGen_succ mat tr (mem_range.1 ht).le E]
    rw [hB, xin_resGen_succ mat tr (le_refl k) E]
  · refine ((tight_const _).mul (hxE.pow (fun n E => ip_self_nonneg _) r)
      (fun n E => pow_nonneg (ip_self_nonneg _) r)).mul
      ((Tight.sum _ fun s hs => hans s (Nat.lt_succ_iff.1 (mem_range.1 hs))).add (Tight.sum _ hBt)) ?_
    intro n E
    refine add_nonneg (sum_nonneg fun s _ => mom_nonneg _ _) (sum_nonneg fun t _ => ?_)
    split_ifs
    · exact mul_nonneg (pow_nonneg (ip_self_nonneg _) _) (mom_nonneg _ _)
    · exact le_rfl

end G1

end TensorEngine.Programs.StableDeg
