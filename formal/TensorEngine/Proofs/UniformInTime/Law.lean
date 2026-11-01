import TensorEngine.Proofs.UniformInTime.Tanh
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

/-! The executed initialization law and transport from the finite-horizon program to one weight space. -/

open MeasureTheory ProbabilityTheory Filter TensorEngine.Programs TensorEngine.Programs.GenX
open scoped Topology BigOperators

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

private def weightArrays (w : Weights n) := (w.U, w.W, w.v)

instance : MeasurableSpace (Weights n) := MeasurableSpace.comap weightArrays inferInstance

private lemma measurable_weights {Ω : Type*} [MeasurableSpace Ω] (f : Ω → Weights n)
    (hU : Measurable (fun ω => (f ω).U)) (hW : Measurable (fun ω => (f ω).W))
    (hv : Measurable (fun ω => (f ω).v)) : Measurable f :=
  measurable_comap_iff.mpr (hU.prodMk (hW.prodMk hv))

@[fun_prop] lemma measurable_U : Measurable (Weights.U (n := n)) :=
  measurable_fst.comp (comap_measurable weightArrays)

@[fun_prop] lemma measurable_W : Measurable (Weights.W (n := n)) :=
  measurable_fst.comp (measurable_snd.comp (comap_measurable weightArrays))

@[fun_prop] lemma measurable_v : Measurable (Weights.v (n := n)) :=
  measurable_snd.comp (measurable_snd.comp (comap_measurable weightArrays))

/-- Independent scalar coordinates for the two vectors and hidden matrix. -/
abbrev Seed (n : ℕ) := Fin n ⊕ ((Fin n × Fin n) ⊕ Fin n)

/-- The unused second input column is identically zero. -/
def ofSeed (s : Seed n → ℝ) : Weights n where
  U i := ![s (Sum.inl i), 0]
  W i j := s (Sum.inr (Sum.inl (i, j)))
  v i := s (Sum.inr (Sum.inr i))

lemma measurable_ofSeed (n : ℕ) : Measurable (ofSeed (n := n)) := by
  apply measurable_weights
  · apply Measurable.of_eval
    intro i
    apply Measurable.of_eval
    intro j
    fin_cases j
    · exact measurable_pi_apply _
    · exact measurable_const
  · exact Measurable.of_eval fun i => Measurable.of_eval fun j => measurable_pi_apply _
  · exact Measurable.of_eval fun i => measurable_pi_apply _

/-- The Gaussian law of the executed weights, with U's second column zero. -/
def weightsLaw (n : ℕ) : Measure (Weights n) := (stdG (Seed n)).map ofSeed

instance (n : ℕ) : IsProbabilityMeasure (weightsLaw n) :=
  by
    unfold weightsLaw
    infer_instance

/-- Program instructions zero and one use two distinct fresh matrices. -/
def initialCoeff (T : ℕ) (s : Seed n) (a : Idx (tK T + 1) n) : ℝ :=
  match s with
  | Sum.inl i => if a.1 = (⟨1, by
        unfold tK bsz
        omega⟩ : Fin (tK T + 1)) ∧ a.2.1 = i then (Real.sqrt n)⁻¹ else 0
  | Sum.inr (Sum.inl ij) => if a.1 = 0 ∧ a.2 = ij then 1 else 0
  | Sum.inr (Sum.inr i) =>
    if a.1 = (⟨2, by
        unfold tK bsz
        omega⟩ : Fin (tK T + 1)) ∧ a.2.1 = i then (Real.sqrt n)⁻¹ else 0

private def seedMap (T n : ℕ) : (Idx (tK T + 1) n → ℝ) →ₗ[ℝ] (Seed n → ℝ) where
  toFun Ws s := ∑ a, initialCoeff T s a * Ws a
  map_add' _ _ := by
    ext s
    simp [mul_add, Finset.sum_add_distrib]
  map_smul' c Ws := by
    ext s
    simp [Finset.mul_sum, mul_comm, mul_assoc]

private lemma seedMap_gram (T : ℕ) (hn : 0 < n) (i j : Seed n) :
    ∑ a, coefOf (seedMap T n) i a * coefOf (seedMap T n) j a = if i = j then 1 else 0 := by
  have hcoef (s : Seed n) (a : Idx (tK T + 1) n) :
      coefOf (seedMap T n) s a = initialCoeff T s a := by
    simp [coefOf, seedMap, Pi.single_apply, mul_ite]
  simp_rw [hcoef]
  have hK : 2 < tK T + 1 := by
        unfold tK bsz
        omega
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  have hs2 := Real.sq_sqrt (Nat.cast_nonneg n)
  have h01 : (0 : Fin (tK T + 1)) ≠ ⟨1, by omega⟩ := by
    intro he
    have := congrArg Fin.val he
    norm_num at this
  have h02 : (0 : Fin (tK T + 1)) ≠ ⟨2, by omega⟩ := by
    intro he
    have := congrArg Fin.val he
    norm_num at this
  have h12 : (⟨1, by omega⟩ : Fin (tK T + 1)) ≠ ⟨2, by omega⟩ := by
    intro he
    have := congrArg Fin.val he
    norm_num at this
  rcases i with i | (⟨i, k⟩ | i) <;> rcases j with j | (⟨j, l⟩ | j) <;>
    simp [initialCoeff, Fintype.sum_prod_type, mul_ite, ite_mul,
      ite_and, Finset.sum_ite_irrel, Prod.ext_iff, h01, h02, h12, Ne.symm h01, Ne.symm h02, Ne.symm h12]
  all_goals split_ifs <;> simp_all [eq_comm]
  all_goals field_simp
  all_goals nlinarith [Real.sq_sqrt (Nat.cast_nonneg n)]

/-- Initial program weights: two normalized Gaussian row sums and the untouched matrix zero. -/
def init (T : ℕ) (Ws : Idx (tK T + 1) n → ℝ) : Weights n := ofSeed (seedMap T n Ws)

/-- The normalized row sums have independent standard Gaussian coordinates. -/
theorem measurePreserving_init (T n : ℕ) :
    MeasurePreserving (init T) (matsLaw (tK T + 1) n) (weightsLaw n) := by
  have hm : Measurable (seedMap T n) :=
    (LinearMap.continuous_of_finiteDimensional (seedMap T n)).measurable
  have hmap : (matsLaw (tK T + 1) n).map (seedMap T n) = stdG (Seed n) := by
    by_cases hn : 0 < n
    · exact map_linear_orthonormal (seedMap T n) (seedMap_gram T hn)
    · have hn0 : n = 0 := by omega
      subst n
      apply map_linear_orthonormal
      intro i
      exact isEmptyElim i
  refine ⟨(measurable_ofSeed n).comp hm, ?_⟩
  change (matsLaw (tK T + 1) n).map (ofSeed ∘ seedMap T n) = _
  rw [← Measure.map_map (measurable_ofSeed n) hm, hmap]
  rfl

private lemma program_restrict {M n k K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (X : InMap) (Ws : Idx M n → ℝ) (hk : k ≤ K) :
    (fun i (c : Fin k) => gvarsT mat tr X n K Ws i (Fin.castLE hk c)) =
      gvarsT mat tr X n k Ws := by
  induction K, hk using Nat.le_induction with
  | base => rfl
  | succ K hK ih =>
      funext i c
      have he : ∀ p, (Fin.castLE p c : Fin (K + 1)) =
          Fin.castSucc (Fin.castLE hK c) := fun _ => rfl
      rw [he]
      change Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr X n K Ws i) _
        (Fin.castSucc (Fin.castLE hK c)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun ih i) c

/-- The first two G-vars are row sums, rather than single entries or resampled variables. -/
theorem initial_rows (η y : ℝ) (T : ℕ) (Ws : Idx (tK T + 1) n → ℝ) (i : Fin n) :
    (tRw Real.tanh D (fun f => f - y) η T Ws i 0 =
      (∑ j, Ws (⟨1, by
        unfold tK bsz
        omega⟩, i, j)) / Real.sqrt n) ∧
    (tRw Real.tanh D (fun f => f - y) η T Ws i 1 =
      (∑ j, Ws (⟨2, by
        unfold tK bsz
        omega⟩, i, j)) / Real.sqrt n) := by
  have hK : 2 ≤ tK T := by
        unfold tK bsz
        omega
  have hr := program_restrict (tMat T) (tTr T)
    (xM (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η T)
      (tPsi Real.tanh D (fun f => f - y) η T)) Ws hK
  have h0 := congrFun (congrFun hr i) (0 : Fin 2)
  have h1 := congrFun (congrFun hr i) (1 : Fin 2)
  have hmat0 : tMat T 0 = ⟨1, by omega⟩ := by
    simp [tMat, isW, tK, bsz]
    omega
  have hmat1 : tMat T 1 = ⟨2, by omega⟩ := by
    simp [tMat, isW, tK, bsz]
  constructor
  · change eg (tG Real.tanh D (fun f => f - y) η T Ws i) 0 = _
    rw [eg, dite_eq_left (by omega)]
    dsimp only [tG]
    rw [show (⟨0, by omega⟩ : Fin (tK T)) = Fin.castLE hK (0 : Fin 2) from rfl, h0]
    simp [gvarsT, Fin.snoc, tTr, GenX.xin, xM, tPhi, hmat0,
      TensorEngine.Ops.linear_apply, blk, div_eq_mul_inv, mul_comm]
  · change eg (tG Real.tanh D (fun f => f - y) η T Ws i) 1 = _
    rw [eg, dite_eq_left (by omega)]
    dsimp only [tG]
    rw [show (⟨1, by omega⟩ : Fin (tK T)) = Fin.castLE hK (1 : Fin 2) from rfl, h1]
    simp [gvarsT, Fin.snoc, tTr, GenX.xin, xM, tPhi, hmat1,
      TensorEngine.Ops.linear_apply, blk, div_eq_mul_inv, mul_comm]

/-- The initialization is exactly the weights read by tState at time zero. -/
theorem init_eq_tState_zero (η y : ℝ) (T : ℕ) (Ws : Idx (tK T + 1) n → ℝ) :
    ((init T Ws).U, (init T Ws).W, (init T Ws).v) =
      tState Real.tanh D (fun f => f - y) η T Ws 0 := by
  simp only [init, ofSeed, seedMap, LinearMap.coe_mk, AddHom.coe_mk, tState]
  apply Prod.ext
  · funext i j
    dsimp only
    rw [(initial_rows η y T Ws i).1]
    fin_cases j
    · simp [initialCoeff, Fintype.sum_prod_type, ite_and,
        div_eq_mul_inv, mul_comm, Finset.sum_ite_irrel]
      rw [Finset.sum_eq_single i]
      · simp [Finset.mul_sum]
      · intro j _ hji
        simp [hji]
      · simp
    · rfl
  · apply Prod.ext
    · funext i j
      simp [initialCoeff, Fintype.sum_prod_type, ite_and, ite_mul, blk, Prod.ext_iff]
    · funext i
      dsimp only
      rw [(initial_rows η y T Ws i).2]
      simp [initialCoeff, Fintype.sum_prod_type, ite_and,
        div_eq_mul_inv, mul_comm, Finset.sum_ite_irrel]
      rw [Finset.sum_eq_single i]
      · simp [Finset.mul_sum]
      · intro j _ hji
        simp [hji]
      · simp

/-- Execution after initialization is independent of the chosen finite program horizon. -/
theorem tState_eq_run (η y : ℝ) (T : ℕ) (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    tState Real.tanh D (fun f => f - y) η T Ws t =
      ((run η y (init T Ws) t).U, (run η y (init T Ws) t).W,
        (run η y (init T Ws) t).v) := by
  induction t with
  | zero => exact (init_eq_tState_zero η y T Ws).symm
  | succ t ih =>
      rw [tState, ih]
      have he := Function.iterate_succ_apply' (step η y) t (init T Ws)
      change _ = weightArrays ((step η y)^[t + 1] (init T Ws))
      rw [he]
      rfl

/-- Convergence to a constant transfers to the target of a measure-preserving map. -/
theorem cvp_of_measurePreserving {Ω Ξ : ℕ → Type*}
    [∀ n, MeasurableSpace (Ω n)] [∀ n, MeasurableSpace (Ξ n)]
    (μ : ∀ n, Measure (Ω n)) (ν : ∀ n, Measure (Ξ n))
    (φ : ∀ n, Ω n → Ξ n) (hφ : ∀ n, MeasurePreserving (φ n) (μ n) (ν n))
    (f : ∀ n, Ξ n → ℝ) (hf : ∀ n, Measurable (f n)) (L : ℝ)
    (h : CvP μ (fun n ω => f n (φ n ω)) L) : CvP ν f L := by
  intro ε hε
  have he (n : ℕ) : ν n {ω | ε ≤ |f n ω - L|} =
      μ n {ω | ε ≤ |f n (φ n ω) - L|} := by
    have hm : MeasurableSet {ω | ε ≤ |f n ω - L|} :=
      measurableSet_le measurable_const (continuous_abs.measurable.comp ((hf n).sub_const L))
    rw [← (hφ n).map_eq, Measure.map_apply (hφ n).measurable hm]
    rfl
  simpa only [he] using h ε hε

@[fun_prop] private lemma measurable_tanh : Measurable Real.tanh := by
  have he : Real.tanh = fun x => Real.sinh x / Real.cosh x :=
    funext Real.tanh_eq_sinh_div_cosh
  rw [he]
  fun_prop

private lemma measurable_out (n : ℕ) :
    Measurable (fun w : Weights n => netOut Real.tanh w.W w.U w.v input) := by
  simp only [netOut, netH2, netH1, TensorEngine.Ops.linear_apply]
  fun_prop

private lemma measurable_step (η y : ℝ) (n : ℕ) : Measurable (step (n := n) η y) := by
  apply measurable_weights
  · change Measurable (fun w : Weights n =>
      netStepU Real.tanh D (fun f => f - y) η w.W w.U w.v input)
    apply Measurable.of_eval
    intro i
    apply Measurable.of_eval
    intro j
    simp only [netStepU, netGradU, netDx1, netDelta2, netOut, netH2, netH1,
      TensorEngine.Ops.linear_apply, TensorEngine.Ops.linearT_apply, D]
    fun_prop
  · change Measurable (fun w : Weights n =>
      netStepW Real.tanh D (fun f => f - y) η w.W w.U w.v input)
    apply Measurable.of_eval
    intro i
    apply Measurable.of_eval
    intro j
    simp only [netStepW, netGradW, netDelta2, netOut, netH2, netH1,
      TensorEngine.Ops.linear_apply, D]
    fun_prop
  · change Measurable (fun w : Weights n =>
      netStepV Real.tanh (fun f => f - y) η w.W w.U w.v input)
    apply Measurable.of_eval
    intro i
    simp only [netStepV, netGradV, netOut, netH2, netH1, TensorEngine.Ops.linear_apply]
    fun_prop

private lemma measurable_run (η y : ℝ) (t n : ℕ) :
    Measurable (fun w : Weights n => run η y w t) := by
  exact (measurable_step η y n).iterate t

/-- The finite-time limit supplied by the NETSOR program at its own time horizon. -/
def fixedLimit (η y : ℝ) (t : ℕ) : ℝ :=
  ∫ ξ, tPsi Real.tanh D (fun f => f - y) η t (outIdx t t)
    (fun c : Fin (outIdx t t) => pg
      (thetaStarG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
        (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) 4 c c)
    (zG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t) (outIdx t t)
      (thetaStarG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
        (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) ξ)
    ∂(stdPi (outIdx t t))

/-- The conclusion of tExec_out_limit_free at T = t transfers to the common executed weight law. -/
theorem fixed_time_transport (η y : ℝ) (t : ℕ)
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK t + 1) n {Ws | ε ≤
      |netOut Real.tanh (tState Real.tanh D (fun f => f - y) η t Ws t).2.1
        (tState Real.tanh D (fun f => f - y) η t Ws t).1
        (tState Real.tanh D (fun f => f - y) η t Ws t).2.2 ![1, 0]
      - ∫ ξ, tPsi Real.tanh D (fun f => f - y) η t (outIdx t t)
          (fun c : Fin (outIdx t t) => pg
            (thetaStarG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) 4 c c)
          (zG (tMat t) (tTr t) (fun _ => 1) (tPhi Real.tanh D (fun f => f - y) η t)
            (outIdx t t) (thetaStarG (tMat t) (tTr t) (fun _ => 1)
              (tPhi Real.tanh D (fun f => f - y) η t)
              (tPsi Real.tanh D (fun f => f - y) η t) (tK t) (outIdx t t)) ξ)
          ∂(stdPi (outIdx t t))|}) atTop (𝓝 0)) :
    CvP weightsLaw (fun _n w => netOut Real.tanh (run η y w t).W
      (run η y w t).U (run η y w t).v input) (fixedLimit η y t) := by
  apply cvp_of_measurePreserving (fun n => matsLaw (tK t + 1) n) weightsLaw
    (fun _ => init t) (measurePreserving_init t)
    (fun n w => netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input)
    (fun n => (measurable_out n).comp (measurable_run η y t n)) (fixedLimit η y t)
  intro ε hε
  simpa only [CvP, tState_eq_run, fixedLimit, input] using h ε hε

end

end TensorEngine.UniformInTime.Tanh

#print axioms TensorEngine.UniformInTime.Tanh.measurePreserving_init

#print axioms TensorEngine.UniformInTime.Tanh.initial_rows
#print axioms TensorEngine.UniformInTime.Tanh.init_eq_tState_zero
#print axioms TensorEngine.UniformInTime.Tanh.tState_eq_run
#print axioms TensorEngine.UniformInTime.Tanh.cvp_of_measurePreserving
#print axioms TensorEngine.UniformInTime.Tanh.fixed_time_transport
