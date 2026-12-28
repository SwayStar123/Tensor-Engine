/- Proofs of the generated claim statements of area Recurrence (`TensorEngine/Generated/Recurrence.lean`, generated
   from `tensor_engine/claims/recurrence.py`): the gated delta rule's scan (unrolling, the contraction of its
   transition, the state bound, the read's second moment, the exact gradients of the read and of one step), the
   short causal convolution's window sum, and the bounded decay gate. One `<claim>_identity_holds` and one
   `<claim>_scaling_holds` per claim. -/
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.Field.GeomSum
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal.Elementwise
import TensorEngine.OpsReal.Gates
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.Recurrence.Backward
import TensorEngine.Proofs.Recurrence.DecayWeights
import TensorEngine.Proofs.Recurrence.SharedProjectionWitness

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### delta_rule_unroll -/

theorem delta_rule_unroll_identity_holds : delta_rule_unroll_identity := by
  intro n m e α β k v S Φ h0 hS hΦ0 hΦ t
  have hstate : ∀ t i j, S t i j = ∑ s ∈ Finset.range t, β s * v s j * Φ t (s + 1) (k s) i := by
    intro t
    induction t with
    | zero => intro i j; simp [h0]
    | succ t ih =>
      intro i j
      rw [hS, Finset.sum_range_succ, hΦ0]
      have hrw : ∀ s ∈ Finset.range t, β s * v s j * Φ (t + 1) (s + 1) (k s) i
          = β s * v s j * (α t i * Φ t (s + 1) (k s) i
              - e * β t * k t i * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l)) := by
        intro s hs
        rw [hΦ t (s + 1) (k s) (Finset.mem_range.mp hs)]
      rw [Finset.sum_congr rfl hrw]
      simp only [ih]
      have hl : ∑ l, k t l * (α t l * ∑ s ∈ Finset.range t, β s * v s j * Φ t (s + 1) (k s) l)
          = ∑ s ∈ Finset.range t, β s * v s j * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l) := by
        simp only [Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun l _ => by ring
      have hr : ∑ s ∈ Finset.range t, β s * v s j * (α t i * Φ t (s + 1) (k s) i
            - e * β t * k t i * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l))
          = α t i * ∑ s ∈ Finset.range t, β s * v s j * Φ t (s + 1) (k s) i
            - e * β t * k t i * ∑ s ∈ Finset.range t, β s * v s j * ∑ l, k t l * (α t l * Φ t (s + 1) (k s) l) := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun s _ => by ring
      rw [hl, hr]
      ring
  refine ⟨hstate t, fun q j => ?_⟩
  simp only [hstate t, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun i _ => by ring

theorem delta_rule_unroll_scaling_holds : delta_rule_unroll_scaling := by
  intro N b ξq ξk ξv gk gm hN
  simp only [← Real.rpow_add hN]
  congr 1
  ring

theorem delta_rule_contraction_scaling_holds : delta_rule_contraction_scaling := by
  intro N b ξ s hN
  rw [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_state_bound -/

/-- The chain bound in its norm form (`Chain.norm_chain`): forcing ‖w_{t-1}‖ ≤ b at t ≥ 1, ratio a. -/
theorem delta_rule_state_bound_identity_holds : delta_rule_state_bound_identity := by
  intro E _ A w S a b ha hA hw h0 hS
  have hf : ∀ t, 0 ≤ (if t = 0 then 0 else ‖w (t - 1)‖) ∧ (if t = 0 then 0 else ‖w (t - 1)‖) ≤ b := fun t => by
    split_ifs
    · exact ⟨le_rfl, (norm_nonneg _).trans (hw 0)⟩
    · exact ⟨norm_nonneg _, hw _⟩
  have hc := Chain.norm_chain (fun _ => ha) hA h0 hS
  refine ⟨fun t => (hc t).trans ?_, fun ha1 t => (hc t).trans (Chain.contractive (fun _ => ⟨ha, le_rfl⟩) ha1 hf),
    fun ha1 t => (hc t).trans ((Chain.marginal (fun _ => ⟨ha, ha1⟩) fun s => (hf s).1).trans ?_)⟩
  · calc Chain.response (fun _ => a) (fun t => if t = 0 then 0 else ‖w (t - 1)‖) t
          = ∑ i ∈ Finset.range t, a ^ (t - (i + 1)) * ‖w i‖ := by
            rw [Chain.response, Finset.sum_range_succ']
            simp
      _ ≤ ∑ i ∈ Finset.range t, b * a ^ (t - 1 - i) := Finset.sum_le_sum fun i _ => by
            rw [show t - (i + 1) = t - 1 - i by omega, mul_comm b]
            exact mul_le_mul_of_nonneg_left (hw i) (pow_nonneg ha _)
      _ = b * ∑ i ∈ Finset.range t, a ^ i := by
            rw [← Finset.mul_sum, Finset.sum_range_reflect (fun i => a ^ i) t]
  · rw [Finset.sum_range_succ']
    simpa [mul_comm] using Finset.sum_le_sum fun s (_ : s ∈ Finset.range t) => hw s

theorem delta_rule_state_bound_scaling_holds : delta_rule_state_bound_scaling := by
  intro N μ ω hN
  rw [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_readout_moment -/

theorem delta_rule_readout_moment_identity_holds : delta_rule_readout_moment_identity := by
  intro Ω _ _ T a v ha horth
  refine ⟨?_, fun ω => ?_⟩
  · have e : ∀ ω, ∑ s, a s ω * v s = ∑ s, v s * a s ω := fun ω => Finset.sum_congr rfl fun s _ => mul_comm _ _
    simp_rw [e]
    exact Gram.expand_orth a v (Gram.pairInt_of_memLp ha) horth
  · simpa using sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun s => a s ω * v s)

theorem delta_rule_readout_moment_scaling_holds : delta_rule_readout_moment_scaling := by
  intro N t w ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  constructor <;> (congr 1; ring)

/-! ### delta_rule_backward_query -/

open Chain.Reverse in
/-- The read q ↦ Sᵀq as a rank-one pairing ⟨q doᵀ, S⟩ (`pair_jet`). -/
theorem delta_rule_backward_query_identity_holds : delta_rule_backward_query_identity := by
  refine ⟨fun n m S q u dout => ?_, fun n m T β v P dout i => ?_⟩
  · have hj : Jet (fun z => rank (fun i => q i + z * u i) dout)
        (rank u dout) := fun i j => (line q u i).mul_const (dout j)
    exact ((pair_jet hj (fixed S)).congr_deriv (by
      rw [pair_zero, add_zero, rank_proj]; rfl)).congr_of_eventuallyEq
      (Filter.Eventually.of_forall fun z => (rank_probe _ dout S).symm)
  · simp only [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => by ring

theorem delta_rule_backward_query_scaling_holds : delta_rule_backward_query_scaling := by
  intro N b ξk ξv γ gv gm hN
  simp only [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_backward_value -/

open Chain.Reverse in
/-- The unrolled read o = c v is an affine step in v; its pullback is cᵀ (`affine`). -/
theorem delta_rule_backward_value_identity_holds : delta_rule_backward_value_identity := by
  intro T m c v u dout
  obtain ⟨Y, hy, hp⟩ := affine (fixed c) (fixed 0) _ _
    fun s => line (v s) (u s)
  refine ((pair_jet (fixed dout) hy).congr_deriv ?_).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun z => ?_)
  · simp [hp]
    rfl
  · simp [pair, mm]

theorem delta_rule_backward_value_scaling_holds : delta_rule_backward_value_scaling := by
  intro N b ξq ξk γ gk gm hN
  simp only [← Real.rpow_add hN]
  congr 1
  ring

/-! ### delta_rule_backward_key -/

/-- (x - y)² ≤ 2 (x² + y²): a gradient's two paths bound it up to a constant. -/
lemma split_sq (x y : ℝ) : (x - y) ^ 2 ≤ 2 * (x ^ 2 + y ^ 2) := by nlinarith [sq_nonneg (x + y)]

open Chain.Reverse in
/-- The rank-one step's key share (`rank_one`). -/
theorem delta_rule_backward_key_identity_holds : delta_rule_backward_key_identity := by
  intro n m e β α k u v S G
  refine ⟨(frozen S G e (vfixed α) (line k u) (vfixed v)
    (hasDerivAt_const (0 : ℝ) β)).congr_deriv ?_, fun _ => split_sq _ _⟩
  simp only [slots, proj, probe, rows, dotProduct,
    eraseT, rank, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, zero_mul,
    mul_zero, Finset.sum_const_zero, zero_add, add_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Finset.mul_sum, mul_sub, mul_add, sub_mul, add_mul, Finset.sum_sub_distrib]
  simp only [mul_comm, mul_left_comm]
  ring

theorem delta_rule_backward_key_scaling_holds : delta_rule_backward_key_scaling := by
  intro N b ξq ξk ξv γ gv gk gm hN
  constructor
  · simp only [← Real.rpow_add hN]
    congr 1
    ring
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring

/-! ### delta_rule_backward_beta -/

open Chain.Reverse in
/-- The rank-one step's write-strength share: the residual paired with Gᵀk (`rank_one`). -/
theorem delta_rule_backward_beta_identity_holds : delta_rule_backward_beta_identity := by
  intro n m e β α k v S G
  have hb : HasDerivAt (fun z : ℝ => β + z) 1 0 := by simpa using (hasDerivAt_id (0 : ℝ)).const_add β
  refine ⟨(frozen S G e (vfixed α) (vfixed k) (vfixed v)
    hb).congr_deriv ?_, ?_⟩
  · simp only [slots, proj, probe, rows, dotProduct,
      eraseT, rank, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, zero_mul,
      mul_zero, Finset.sum_const_zero, zero_add, add_zero, one_mul]
    simp only [Finset.sum_mul]
    conv_lhs => rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  · simp only [mul_sub, Finset.sum_sub_distrib]
    exact split_sq _ _

theorem delta_rule_backward_beta_scaling_holds : delta_rule_backward_beta_scaling := by
  intro N b ξq ξk ξv γ gk gv gm hN
  constructor
  · simp only [← Real.rpow_add hN]
    congr 1
    ring
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring

/-! ### delta_rule_backward_decay -/

open Chain.Reverse in
/-- The rank-one step's decay share: the old state against the post-erasure cotangent (`rank_one`). -/
theorem delta_rule_backward_decay_identity_holds : delta_rule_backward_decay_identity := by
  intro n m e β α k u v S G
  refine ⟨(frozen S G e (line α u) (vfixed k) (vfixed v)
    (hasDerivAt_const (0 : ℝ) β)).congr_deriv ?_, fun i => ?_⟩
  · simp only [slots, proj, probe, rows, dotProduct,
      eraseT, rank, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, zero_mul,
      mul_zero, Finset.sum_const_zero, add_zero]
    exact Finset.sum_congr rfl fun i _ => by simp only [mul_assoc]
  · simp only [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
    have h : ∑ j, ∑ l, S i j * (e * β * k i * (k l * G l j)) = ∑ j, ∑ l, e * β * k i * (S i j * (k l * G l j)) :=
      Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun l _ => by ring
    rw [h]
    exact split_sq _ _

theorem delta_rule_backward_decay_scaling_holds : delta_rule_backward_decay_scaling := by
  intro N b ξq ξk ξv γ gv gk gm gc hN
  constructor
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring
  · simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
    congr 1
    ring

/-! ### delta_rule_decay_weights -/

theorem delta_rule_decay_weights_identity_holds : delta_rule_decay_weights_identity :=
  ⟨fun T dk dv q k v β t j => ⟨fun decay => DecayWeights.deltaRuleScan_read q k v decay β t j,
    fun a => DecayWeights.deltaRuleScan_read_scalar q k v a β t j⟩,
    fun _ _ _ h0 h1 h => DecayWeights.weight_sums_le h0 h1 h,
    fun erase q k v α β Φ hΦ0 hΦ t _ _ hρ0 hρ1 hB hα hβ hqk =>
      ⟨fun j => RecurrenceProofs.WriteErasure.scan_read erase k α v β Φ hΦ0 hΦ q t j,
        DecayWeights.read_weights_le erase k α β Φ hΦ0 hΦ q t hρ0 hρ1 hB hα hβ hqk⟩,
    fun erase k α β => ⟨_, RecurrenceProofs.WriteErasure.transport_spec erase k α β⟩⟩

theorem delta_rule_decay_weights_scaling_holds : delta_rule_decay_weights_scaling := by
  intro N g ρ K B S₁ S₂ hB hK h1 h2
  rw [one_mul]
  rw [← mul_one_div] at h1 h2
  have hB2 : 0 < B ^ 2 := by positivity
  refine ⟨(div_le_iff₀ hB).2 ?_, (div_le_iff₀ hB2).2 ?_⟩
  · nlinarith [mul_le_mul_of_nonneg_left hK hB.le]
  · nlinarith [mul_le_mul_of_nonneg_left hK hB2.le]

/-! ### delta_rule_state_cap -/

theorem delta_rule_state_cap_identity_holds : delta_rule_state_cap_identity :=
  ⟨fun k α β => ⟨RecurrenceProofs.WriteErasure.transport true k α β, by
    simpa using RecurrenceProofs.WriteErasure.transport_spec true k α β⟩, write_erasure_telescope⟩

theorem delta_rule_state_cap_scaling_holds : delta_rule_state_cap_scaling := by
  intro N g dk b c Q θ₀ K hdk hθ h1 h2 hg
  have hθc : 0 < b * c := by linarith
  have hgap : 0 < 2 - b * c := by linarith
  have hh : θ₀ ^ 2 ≤ b * c * (2 - b * c) := by nlinarith
  refine ⟨by field_simp, ?_⟩
  rw [one_mul]
  calc dk / (b * c * (2 - b * c)) ≤ K * N ^ g / θ₀ ^ 2 :=
        div_le_div₀ (by linarith) hg (by positivity) hh
    _ = K / θ₀ ^ 2 * N ^ g := by ring

/-! ### shortconv_window -/

theorem shortconv_window_identity_holds : shortconv_window_identity := by
  intro Ω _ _ K s w u hwL2 huL2 horth hvar hind
  refine ⟨?_, fun ω => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => w j ω) (fun j => u j ω)⟩
  -- E[(w_j w_j')(u_j u_j')] = E[w_j w_j'] E[u_j u_j'] (the tap vector and the window vector are independent)
  have hprod : ∀ j j', ∫ ω, (w j ω * w j' ω) * (u j ω * u j' ω)
      = (∫ ω, w j ω * w j' ω) * ∫ ω, u j ω * u j' ω := by
    intro j j'
    have h := hind.comp (φ := fun x : Fin K → ℝ => x j * x j') (ψ := fun y : Fin K → ℝ => y j * y j')
      (by fun_prop) (by fun_prop)
    exact h.integral_fun_mul_eq_mul_integral ((hwL2 j).integrable_mul (hwL2 j')).aestronglyMeasurable
      ((huL2 j).integrable_mul (huL2 j')).aestronglyMeasurable
  have hint : ∀ j j', Integrable (fun ω => (w j ω * w j' ω) * (u j ω * u j' ω)) := by
    intro j j'
    have h := hind.comp (φ := fun x : Fin K → ℝ => x j * x j') (ψ := fun y : Fin K → ℝ => y j * y j')
      (by fun_prop) (by fun_prop)
    exact h.integrable_mul ((hwL2 j).integrable_mul (hwL2 j')) ((huL2 j).integrable_mul (huL2 j'))
  have hcross : ∀ j j', ∫ ω, w j ω * w j' ω = if j = j' then s ^ 2 else 0 := by
    intro j j'
    split_ifs with h
    · subst h
      simpa [sq] using hvar j
    · exact horth j j' h
  have huu : ∀ j, ∫ ω, u j ω * u j ω = ∫ ω, (u j ω) ^ 2 := fun j => by simp [sq]
  calc ∫ ω, (∑ j, w j ω * u j ω) ^ 2
      = ∫ ω, ∑ j, ∑ j', (w j ω * w j' ω) * (u j ω * u j' ω) := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun j' _ => by ring
    _ = ∑ j, ∑ j', ∫ ω, (w j ω * w j' ω) * (u j ω * u j' ω) := by
        rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun j' _ => hint j j']
        exact Finset.sum_congr rfl fun j _ => integral_finsetSum _ fun j' _ => hint j j'
    _ = s ^ 2 * ∑ j, ∫ ω, (u j ω) ^ 2 := by
        simp only [hprod, hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true, huu,
          Finset.mul_sum]

theorem shortconv_window_scaling_holds : shortconv_window_scaling := by
  intro N σ t ξ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  constructor <;> (congr 1; ring)

/-! ### bounded_decay_forward -/

/-- d/dy exp(gmin sigmoid(y)) = gmin sigmoid (1 - sigmoid) exp(gmin sigmoid). -/
lemma bounded_decay_hasDerivAt (gmin x : ℝ) :
    HasDerivAt (fun y : ℝ => Real.exp (gmin * (1 / (1 + Real.exp (-y)))))
      (gmin * ((1 / (1 + Real.exp (-x))) * (1 - 1 / (1 + Real.exp (-x))))
        * Real.exp (gmin * (1 / (1 + Real.exp (-x))))) x := by
  have hpos : 0 < 1 + Real.exp (-x) := by positivity
  have hd : HasDerivAt (fun y : ℝ => 1 + Real.exp (-y)) (-Real.exp (-x)) x := by
    simpa using ((hasDerivAt_neg x).exp).const_add 1
  have hs : HasDerivAt (fun y : ℝ => (1 + Real.exp (-y))⁻¹) (-(-Real.exp (-x)) / (1 + Real.exp (-x)) ^ 2) x :=
    hd.inv hpos.ne'
  have hs' : HasDerivAt (fun y : ℝ => 1 / (1 + Real.exp (-y)))
      (-(-Real.exp (-x)) / (1 + Real.exp (-x)) ^ 2) x := by
    rw [show (fun y : ℝ => 1 / (1 + Real.exp (-y))) = fun y => (1 + Real.exp (-y))⁻¹ from
      funext fun y => one_div _]
    exact hs
  have hf := (hs'.const_mul gmin).exp
  convert hf using 1
  field_simp
  ring

/-- The executed gate min(exp(-5 sigmoid x), 1 - 2^-24) lies in [exp(-5), 1]. -/
lemma boundedDecay_mem (x : ℝ) : Real.exp (-5) ≤ Ops.boundedDecay x ∧ Ops.boundedDecay x ≤ 1 := by
  rw [Ops.boundedDecay_real, Ops.sigmoid_real]
  have h6 : Real.exp (-5) ≤ 1 / 6 := by
    have hm : Real.exp (-5) * Real.exp 5 = 1 := by rw [← Real.exp_add]; norm_num
    nlinarith [Real.add_one_le_exp (5 : ℝ), Real.exp_pos (-5 : ℝ)]
  refine ⟨le_min (Real.exp_le_exp.mpr (by linarith [Real.sigmoid_lt_one x])) (by linarith),
    (min_le_right _ _).trans (by norm_num)⟩

theorem bounded_decay_forward_identity_holds : bounded_decay_forward_identity := by
  unfold bounded_decay_forward_identity
  refine ⟨boundedDecay_mem, fun gmin hg x => ?_⟩
  have hderiv := bounded_decay_hasDerivAt gmin x
  set E := Real.exp (-x) with hE
  have hEpos : 0 < E := Real.exp_pos _
  set σ := 1 / (1 + E) with hσ
  have hσpos : 0 < σ := by positivity
  have hσle : σ ≤ 1 := by
    rw [hσ, div_le_one (by positivity)]
    linarith
  have hlow : gmin ≤ gmin * σ := by nlinarith
  have hup : gmin * σ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hg hσpos.le
  refine ⟨Real.exp_le_exp.mpr hlow, by simpa using Real.exp_le_exp.mpr hup, hderiv, ?_⟩
  have hss : 0 ≤ σ * (1 - σ) := mul_nonneg hσpos.le (by linarith)
  have hq : σ * (1 - σ) ≤ 1 / 4 := by nlinarith [sq_nonneg (σ - 1 / 2)]
  have hf1 : Real.exp (gmin * σ) ≤ 1 := by simpa using Real.exp_le_exp.mpr hup
  have hf0 : 0 < Real.exp (gmin * σ) := Real.exp_pos _
  rw [abs_mul, abs_mul, abs_of_nonneg hss, abs_of_pos hf0]
  calc |gmin| * (σ * (1 - σ)) * Real.exp (gmin * σ) ≤ |gmin| * (1 / 4) * 1 := by
        gcongr
    _ = |gmin| / 4 := by ring

theorem bounded_decay_forward_scaling_holds : bounded_decay_forward_scaling := by
  intro N _
  simp

end TensorEngine
