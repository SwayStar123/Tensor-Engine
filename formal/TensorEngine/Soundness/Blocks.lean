/- The product law's blocks (W_in, hidden, W_out) as independent product measures: the k = 1 row form (`rows_mp`),
   the hidden weights' operator norm, the first layer's and readout's laws, and the readout's tail and
   anti-concentration given the rest (`f0_tail`, `f0_small`). -/
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Soundness.Rates
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.Vec

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdPi stdG)

section WP4

variable {k d : ℕ}

instance law_isProb (n : ℕ) : IsProbabilityMeasure (law k d n) :=
  inferInstanceAs (IsProbabilityMeasure (stdG (Par k d n)))

/-- The rows (W_in row i, Z_out,i) of a k = 1 draw. -/
def rowsOf {n : ℕ} (z : Par 1 d n → ℝ) : Fin n → Fin (d + 1) → ℝ :=
  fun i => Fin.snoc (α := fun _ => ℝ) (fun a => z (.inl (i, a))) (z (.inr (.inr i)))

/-- The k = 1 entries are indexed by the rows (i, a), a ≤ d: W_in's d columns, then W_out's. -/
private def rowIndex (d n : ℕ) : Par 1 d n ≃ Fin n × Fin (d + 1) where
  toFun
    | .inl (i, a) => (i, a.castSucc)
    | .inr (.inl (m, _, _)) => absurd m.isLt (by simp)
    | .inr (.inr i) => (i, Fin.last d)
  invFun p := Fin.lastCases (.inr (.inr p.1)) (fun a => .inl (p.1, a)) p.2
  left_inv := by
    rintro (⟨i, a⟩ | ⟨m, _, _⟩ | i)
    · simp
    · exact absurd m.isLt (by simp)
    · simp
  right_inv := by
    rintro ⟨i, a⟩
    refine Fin.lastCases ?_ (fun a => ?_) a <;> simp

private lemma rowsOf_eq {n : ℕ} (z : Par 1 d n → ℝ) :
    rowsOf z = Function.curry (fun p => z ((rowIndex d n).symm p)) := by
  funext i a
  refine Fin.lastCases ?_ (fun a => ?_) a <;> simp [rowsOf, rowIndex]

private lemma mp_curry (n m : ℕ) : MeasurePreserving (MeasurableEquiv.curry (Fin n) (Fin m) ℝ)
    (Measure.pi fun _ : Fin n × Fin m => gaussianReal 0 1)
    (Measure.pi fun _ : Fin n => Measure.pi fun _ : Fin m => gaussianReal 0 1) := by
  refine ⟨MeasurableEquiv.measurable _, ?_⟩
  simp_rw [← Measure.infinitePi_eq_pi]
  exact Measure.infinitePi_map_curry (fun _ _ => gaussianReal 0 1)

lemma rows_mp (n : ℕ) : MeasurePreserving (rowsOf (d := d) (n := n)) (law 1 d n) (Limits.weightLaw n (d + 1)) := by
  have h1 := measurePreserving_piCongrLeft (α := fun _ : Fin n × Fin (d + 1) => ℝ)
    (fun _ => gaussianReal 0 1) (rowIndex d n)
  have e : (rowsOf (d := d) (n := n)) =
      ⇑(MeasurableEquiv.curry (Fin n) (Fin (d + 1)) ℝ) ∘ ⇑(MeasurableEquiv.piCongrLeft (fun _ => ℝ) (rowIndex d n)) := by
    funext z i a
    rw [rowsOf_eq]
    simp [MeasurableEquiv.piCongrLeft, Equiv.piCongrLeft, Equiv.piCongrLeft', Function.curry]
  rw [e]
  exact (mp_curry n (d + 1)).comp h1

/-! ### The blocks as marginals -/

private lemma mp_inl {ι ι' : Type*} [Fintype ι] [Fintype ι'] :
    MeasurePreserving (fun (z : ι ⊕ ι' → ℝ) (a : ι) => z (.inl a))
      (Measure.pi fun _ => gaussianReal 0 1) (Measure.pi fun _ => gaussianReal 0 1) :=
  (measurePreserving_fst (μ := Measure.pi fun _ : ι => gaussianReal 0 1)
    (ν := Measure.pi fun _ : ι' => gaussianReal 0 1)).comp
    (measurePreserving_sumPiEquivProdPi (X := fun _ => ℝ) fun _ => gaussianReal 0 1)

private lemma mp_inr {ι ι' : Type*} [Fintype ι] [Fintype ι'] :
    MeasurePreserving (fun (z : ι ⊕ ι' → ℝ) (a : ι') => z (.inr a))
      (Measure.pi fun _ => gaussianReal 0 1) (Measure.pi fun _ => gaussianReal 0 1) :=
  (measurePreserving_snd (μ := Measure.pi fun _ : ι => gaussianReal 0 1)
    (ν := Measure.pi fun _ : ι' => gaussianReal 0 1)).comp
    (measurePreserving_sumPiEquivProdPi (X := fun _ => ℝ) fun _ => gaussianReal 0 1)

/-- W_in's rows are iid standard Gaussian vectors. -/
lemma mp_in (n : ℕ) : MeasurePreserving (fun (z : Par k d n → ℝ) (i : Fin n) (a : Fin d) => z (.inl (i, a)))
    (law k d n) (Limits.weightLaw n d) :=
  (mp_curry n d).comp mp_inl

private lemma mp_hid (n : ℕ) : MeasurePreserving (fun (z : Par k d n → ℝ) (p : Programs.Idx (k - 1) n) => z (.inr (.inl p)))
    (law k d n) (Programs.matsLaw (k - 1) n) :=
  mp_inl.comp mp_inr

private lemma mp_out (n : ℕ) : MeasurePreserving (fun (z : Par k d n → ℝ) (j : Fin n) => z (.inr (.inr j)))
    (law k d n) (stdG (Fin n)) :=
  mp_inr.comp mp_inr

lemma opNorm_hidden (m : Fin (k - 1)) :
    Tendsto (fun n => law k d n
      {z | ¬ Programs.Stab.OpNormLe (fun i j => z (.inr (.inl (m, i, j))) / Real.sqrt n) 8}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (Programs.Stab.opNormBoundC_eight (k - 1) m) (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => ?_)
  have := Measure.le_map_apply (mp_hid (k := k) (d := d) n).aemeasurable
    {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws m i j / Real.sqrt n) 8}
  rwa [(mp_hid (k := k) (d := d) n).map_eq] at this

lemma cvP_rms_out : CvP (law k d) (fun _ z => rms fun j => z (.inr (.inr j))) 1 :=
  CvP.transport (fun n => (mp_out n).measurable) (fun n => (mp_out n).map_eq) cvP_rms_gauss

/-- Every coefficient `c n^p` is positive. -/
lemma coef_pos (S : Setup k d) (p : Coord k → ℝ) (hS : Hyp S) {n : ℕ} (hn : 0 < n) (l : Fin (k + 1)) (κ : Kind) :
    0 < S.c (l, κ) * (n : ℝ) ^ p (l, κ) :=
  mul_pos (hS.consts _) (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _)

/-- h_0 is the first layer's coefficient times the input's response. -/
lemma Setup.hInit_zero (S : Setup k d) (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.hInit p z 0 =
      fun i => (S.c (0, .sigma) * (n : ℝ) ^ p (0, .sigma)) * ∑ a, z (.inl (i, a)) * S.x a := by
  funext i
  simp only [Setup.hInit, Setup.pre, Ops.linear_apply, mul_one, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [Setup.init, layer]
  ring

/-! ### The first layer's responses -/

/-- The input layer's response to `x` on a row `w`. -/
private def resp (x w : Fin d → ℝ) : ℝ := ∑ a, w a * x a

private lemma map_resp (x : Fin d → ℝ) :
    (stdPi d).map (fun w => resp x w) = gaussianReal 0 (∑ a, x a ^ 2).toNNReal :=
  Programs.Stab.map_sum_gaussian x

private lemma integrable_resp_pow (x : Fin d → ℝ) {p : ℕ} (hp : Even p) (hp0 : p ≠ 0) :
    Integrable (fun w => resp x w ^ p) (stdPi d) := by
  have hmeas : Measurable (fun w : Fin d → ℝ => resp x w) := by
    unfold resp
    fun_prop
  have h := (memLp_id_gaussianReal (μ := 0) (v := (∑ a, x a ^ 2).toNNReal) p).integrable_norm_pow hp0
  rw [← map_resp x, integrable_map_measure (by fun_prop) hmeas.aemeasurable] at h
  refine h.congr (Eventually.of_forall fun w => ?_)
  simp only [Function.comp_apply, id, Real.norm_eq_abs]
  exact hp.pow_abs _

private lemma memLp_resp_pow (x : Fin d → ℝ) {p : ℕ} (hp : p ≠ 0) :
    MemLp (fun w => resp x w ^ (2 * p)) 2 (stdPi d) := by
  have hmeas : Measurable (fun w : Fin d → ℝ => resp x w) := by
    unfold resp
    fun_prop
  rw [memLp_two_iff_integrable_sq (by fun_prop)]
  refine (integrable_resp_pow x (p := 4 * p) ⟨2 * p, by ring⟩ (by omega)).congr (Eventually.of_forall fun w => ?_)
  show resp x w ^ (4 * p) = (resp x w ^ (2 * p)) ^ 2
  rw [← pow_mul]
  ring_nf

private lemma integral_resp_sq (x : Fin d → ℝ) : ∫ w, resp x w ^ 2 ∂(stdPi d) = ∑ a, x a ^ 2 := by
  have hmeas : Measurable (fun w : Fin d → ℝ => resp x w) := by
    unfold resp
    fun_prop
  have h : ∫ w, resp x w ^ 2 ∂(stdPi d) = ∫ y, y ^ 2 ∂(gaussianReal 0 (∑ a, x a ^ 2).toNNReal) := by
    rw [← map_resp x, integral_map hmeas.aemeasurable (by fun_prop)]
  have hv := variance_eq_integral (μ := gaussianReal 0 (∑ a, x a ^ 2).toNNReal) (X := fun y : ℝ => y)
    measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at hv
  rw [h]
  simpa [Real.coe_toNNReal _ (Finset.sum_nonneg fun a _ => sq_nonneg (x a))] using hv.symm

lemma cvP_rms_in (x : Fin d → ℝ) :
    CvP (law k d) (fun _ z => rms fun i => ∑ a, z (.inl (i, a)) * x a) (Real.sqrt (∑ a, x a ^ 2)) := by
  have hm : MemLp (fun w => resp x w ^ 2) 2 (stdPi d) := by simpa using memLp_resp_pow x one_ne_zero
  have h := (CvP.pi_mean (stdPi d) hm).sqrt
  rw [integral_resp_sq] at h
  have h2 := CvP.transport (μ' := fun n => law k d n) (f := fun n z i a => z (.inl (i, a)))
    (fun n => (mp_in n).measurable) (fun n => (mp_in n).map_eq) h
  exact h2

lemma tight_fourth_in (x : Fin d → ℝ) :
    Tight (law k d) (fun n z => (∑ i, (∑ a, z (.inl (i, a)) * x a) ^ 4) / n) := by
  have hm : MemLp (fun w => resp x w ^ 4) 2 (stdPi d) := by simpa using memLp_resp_pow x two_ne_zero
  have h := CvP.pi_mean (stdPi d) hm
  have h2 := CvP.transport (μ' := fun n => law k d n) (f := fun n z i a => z (.inl (i, a)))
    (fun n => (mp_in n).measurable) (fun n => (mp_in n).map_eq) h
  exact tight_of_cvP h2

/-! ### The readout given the rest -/

section Readout

variable (S : Setup k d) {n : ℕ}

/-- The entries read before the readout. -/
abbrev Rest (k d n : ℕ) := (Fin n × Fin d) ⊕ (Fin (k - 1) × Fin n × Fin n)

/-- A draw of the rest, with the readout set to 0. -/
private def extend (x : Rest k d n → ℝ) : Par k d n → ℝ :=
  Sum.elim (fun a => x (.inl a)) (Sum.elim (fun b => x (.inr b)) fun _ => 0)

/-- Splitting a draw into the rest and the readout. -/
def splitOut (k d n : ℕ) : (Par k d n → ℝ) ≃ᵐ (Rest k d n → ℝ) × (Fin n → ℝ) :=
  (MeasurableEquiv.piCongrLeft (fun _ => ℝ) (Equiv.sumAssoc _ _ _)).symm.trans
    (MeasurableEquiv.sumPiEquivProdPi fun _ => ℝ)

/-- `splitOut` reads the rest through `Equiv.sumAssoc` and the readout directly. -/
lemma splitOut_apply (z : Par k d n → ℝ) :
    splitOut k d n z = (fun q => z (Equiv.sumAssoc _ _ _ (.inl q)), fun j => z (.inr (.inr j))) := by
  simp [splitOut, MeasurableEquiv.piCongrLeft, Equiv.piCongrLeft, Equiv.piCongrLeft']
  rfl

/-- The rest and the readout are independent. -/
lemma mp_splitOut (n : ℕ) : MeasurePreserving (splitOut k d n) (law k d n)
    ((Measure.pi fun _ : Rest k d n => gaussianReal 0 1).prod (stdG (Fin n))) :=
  (measurePreserving_piCongrLeft (α := fun _ : Par k d n => ℝ) (fun _ => gaussianReal 0 1)
    (Equiv.sumAssoc _ _ _)).symm.trans
    (measurePreserving_sumPiEquivProdPi (X := fun _ => ℝ) fun _ => gaussianReal 0 1)

/-- The pre-activations are measurable in the weights. -/
lemma measurable_pre (hφ : Continuous S.φ) (m : ℕ) (i : Fin n) :
    Measurable fun θ : Par k d n → ℝ => S.pre θ θ m i := by
  induction m generalizing i with
  | zero =>
    simp only [Setup.pre, Ops.linear_apply]
    fun_prop
  | succ m ih =>
    by_cases h : m < k - 1
    · simp only [Setup.pre, h, ↓reduceDIte, Ops.linear_apply]
      refine Measurable.mul (Finset.measurable_sum _ fun j _ => ?_) measurable_const
      exact (measurable_pi_apply _).mul (hφ.measurable.comp (ih j))
    · simp [Setup.pre, h]

/-- The pre-activation h_j reads only W_in and the hidden weights below j. -/
lemma pre_congr {θ θ' : Par k d n → ℝ} (h1 : ∀ a, θ (.inl a) = θ' (.inl a)) {j : ℕ}
    (h2 : ∀ (m : Fin (k - 1)) i l, m.val < j → θ (.inr (.inl (m, i, l))) = θ' (.inr (.inl (m, i, l)))) :
    S.pre θ θ j = S.pre θ' θ' j := by
  induction j with
  | zero =>
    funext i
    simp only [Setup.pre, Ops.linear_apply, h1]
  | succ j ih =>
    funext i
    by_cases h : j < k - 1
    · have := ih fun m i l hm => h2 m i l (by omega)
      simp only [Setup.pre, h, ↓reduceDIte, Ops.linear_apply, this, h2 ⟨j, h⟩ _ _ (Nat.lt_succ_self j)]
    · simp [Setup.pre, h]

/-- The activation feeding the readout, as a function of the rest of the draw. -/
private def readIn (p : Coord k → ℝ) (x : Rest k d n → ℝ) : Fin n → ℝ :=
  fun j => S.φ (S.hInit p (extend x) (k - 1) j)

private lemma measurable_readIn (hφ : Continuous S.φ) (p : Coord k → ℝ) :
    Measurable (readIn S p : (Rest k d n → ℝ) → Fin n → ℝ) := by
  have hθ : Measurable fun x : Rest k d n → ℝ => S.init p (extend x) := by
    refine measurable_pi_iff.2 fun e => ?_
    rcases e with a | b | c <;> simp only [Setup.init, extend, Sum.elim_inl, Sum.elim_inr] <;> fun_prop
  exact measurable_pi_iff.2 fun j => hφ.measurable.comp ((measurable_pre S hφ (k - 1) j).comp hθ)

private lemma readIn_split (p : Coord k → ℝ) (z : Par k d n → ℝ) :
    S.φ ∘ S.hInit p z (k - 1) = readIn S p (splitOut k d n z).1 := by
  have : S.hInit p z (k - 1) = S.hInit p (extend (splitOut k d n z).1) (k - 1) :=
    pre_congr S (fun a => by simp [Setup.init, extend, splitOut_apply])
      (fun b i l _ => by simp [Setup.init, extend, splitOut_apply])
  rw [Function.comp_def, this]
  rfl

private lemma f0_eq (p : Coord k → ℝ) (z : Par k d n → ℝ) :
    S.f0 p z = S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) *
      ∑ j, readIn S p (splitOut k d n z).1 j * (splitOut k d n z).2 j := by
  simp only [Setup.f0, Setup.out, Ops.linear_apply, mul_one, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  have := congrFun (readIn_split S p z) j
  rw [← this, splitOut_apply]
  simp only [Setup.init, Function.comp_apply, Setup.hInit]
  have hl : layer (Sum.inr (Sum.inr j) : Par k d n) = Fin.last k := rfl
  rw [hl]
  ring

private lemma kappa_nonneg (hS : Hyp S) (p : Coord k → ℝ) :
    0 ≤ S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) :=
  mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _)

/-- The threshold is `c n^σ` times the length of the activation feeding the readout. -/
private lemma threshold_eq (p : Coord k → ℝ) (z : Par k d n → ℝ) :
    S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * Real.sqrt n *
        rms (S.φ ∘ S.hInit p z (k - 1)) =
      S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) *
        Real.sqrt (∑ j, readIn S p (splitOut k d n z).1 j ^ 2) := by
  rw [mul_assoc, sqrt_mul_rms, readIn_split S p z]

end Readout

/-- Strict event: with `≤` the event is everything at n = 0 (both sides 0), so the bound fails for t > 1. -/
lemma f0_tail (S : Setup k d) (hS : Hyp S) (p : Coord k → ℝ) {t : ℝ} (ht : 0 < t) (n : ℕ) :
    law k d n {z | t * (S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) * Real.sqrt n *
      rms (S.φ ∘ S.hInit p z (k - 1))) < |S.f0 p z|} ≤ ENNReal.ofReal (1 / t ^ 2) := by
  refine (measure_mono fun z hz => ?_).trans
    (((mp_splitOut n).measure_preimage_equiv _).le.trans
      (gauss_dot_tail (Measure.pi fun _ : Rest k d n => gaussianReal 0 1) (readIn S p)
        (measurable_readIn S hS.smooth.continuous p) ht))
  have hκ := kappa_nonneg S hS p (n := n)
  simp only [Set.mem_ofPred_eq, Set.mem_preimage] at hz ⊢
  rw [threshold_eq, f0_eq, abs_mul, abs_of_nonneg hκ, ← mul_assoc, mul_comm t, mul_assoc] at hz
  exact lt_of_mul_lt_mul_left hz hκ

lemma f0_small (S : Setup k d) (hS : Hyp S) (p : Coord k → ℝ) {t : ℝ} (ht : 0 < t) (n : ℕ) :
    law k d n {z | |S.f0 p z| < t * (S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) *
      Real.sqrt n * rms (S.φ ∘ S.hInit p z (k - 1)))} ≤ ENNReal.ofReal t := by
  refine (measure_mono fun z hz => ?_).trans
    (((mp_splitOut n).measure_preimage_equiv _).le.trans
      (gauss_dot_small (Measure.pi fun _ : Rest k d n => gaussianReal 0 1) (readIn S p)
        (measurable_readIn S hS.smooth.continuous p) ht))
  have hκ := kappa_nonneg S hS p (n := n)
  simp only [Set.mem_ofPred_eq, Set.mem_preimage] at hz ⊢
  rw [threshold_eq, f0_eq, abs_mul, abs_of_nonneg hκ] at hz
  exact lt_of_mul_lt_mul_left (by linarith) hκ

end WP4

end TensorEngine.Soundness
