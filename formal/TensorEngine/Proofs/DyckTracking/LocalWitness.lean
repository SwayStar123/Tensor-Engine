import TensorEngine.Proofs.DyckTracking.FeedbackWitness

/-! A usage whose gate is a polynomial θ-jet only locally: the gate `u_0 · exp (-θ)` reads the mean square of `u_0`,
which is nonnegative, so every centre lies in the half-line `θ > -1` where the gate has jets, while no polynomial bound
in `θ` holds on the whole scalar space. -/

open MeasureTheory Set Filter Real
open scoped Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Exp

/-- The scalars above minus one, where `exp (-θ)` is bounded. -/
def expDomain : Set (Row 1) := {θ | θ 0 ∈ Ioi (-1)}

lemma isOpen_expDomain : IsOpen expDomain :=
  isOpen_Ioi.preimage (continuous_apply 0)

/-- `exp (-θ)` is absolutely continuous along affine sections that stay above minus one. -/
lemma acPair_exp (b : ℝ) {r : ℝ} (hr : 0 < r) (hb : -1 < b - r) :
    acPair (fun t => Real.exp (-(b + r * (2 * t - 1)))) fun t => 2 * r * -Real.exp (-(b + r * (2 * t - 1))) := by
  have hd (t : ℝ) : HasDerivAt (fun t : ℝ => Real.exp (-(b + r * (2 * t - 1))))
      (2 * r * -Real.exp (-(b + r * (2 * t - 1)))) t := by
    have h1 : HasDerivAt (fun t : ℝ => b + r * (2 * t - 1)) (2 * r) t :=
      ((((hasDerivAt_id t).const_mul 2).sub_const 1).const_mul r).const_add b |>.congr_deriv (by
        simp
        ring)
    have h2 : HasDerivAt (fun t : ℝ => -(b + r * (2 * t - 1))) (-(2 * r)) t := h1.neg
    exact h2.exp.congr_deriv (by ring)
  have hL : LipschitzOnWith (Real.toNNReal (2 * r * Real.exp 1)) (fun t => Real.exp (-(b + r * (2 * t - 1))))
      (Icc 0 1) := by
    refine (convex_Icc 0 1).lipschitzOnWith_of_nnnorm_deriv_le (fun t _ => (hd t).differentiableAt) fun t ht => ?_
    rw [(hd t).deriv, ← NNReal.coe_le_coe, coe_nnnorm, Real.norm_eq_abs, Real.coe_toNNReal _ (by positivity),
      mul_neg, abs_neg, abs_of_nonneg (by positivity)]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
    nlinarith [mul_nonneg hr.le ht.1]
  refine acPair.of_hasDerivAt ?_ (Eventually.of_forall hd)
  rw [← uIcc_of_le (zero_le_one : (0 : ℝ) ≤ 1)] at hL
  exact hL.absolutelyContinuousOnInterval

end Exp

section Usage

/-- The mean-square usage, whose transposed use reads the first row coordinate through `exp (-θ)`. -/
def expProgram : Program Bool 1 1 :=
  { rmsProgram with
    φ := fun k x => if k = 0 then 1 else eg x.1 0 * Real.exp (-(if h : 1 ≤ k then x.2 ⟨0, h⟩ else 0)) }

def expUsage : Usage Bool 1 1 where
  skeleton := expProgram
  reads := rmsUsage.reads
  causal := rmsUsage.causal

lemma exp_gate_zero (u : Row 0) (θ : Row 1) : expUsage.skeleton.gate 0 u θ = 1 := rfl

lemma exp_gate_one (u : Row 1) (θ : Row 1) : expUsage.skeleton.gate 1 u θ = eg u 0 * Real.exp (-θ 0) := by
  have hm : expUsage.skeleton.mask (expUsage.skeleton.inputClass 1) u = u := by
    funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    rfl
  simp only [BorelFeedback.VarDim.Program.gate, hm]
  rfl

/-- Both gates have polynomial θ-jets on the scalars above minus one. -/
lemma exp_gate_jet : ∀ k < 2, PolyJet expDomain (expUsage.skeleton.gate k) := by
  intro k hk
  interval_cases k
  · have e : expUsage.skeleton.gate 0 = fun (_ : Row 0) (_ : Row 1) => (1 : ℝ) := by
      funext u θ
      exact exp_gate_zero u θ
    rw [e]
    exact (polyJet_const 1).mono_set (fun _ _ => trivial)
  · have e : expUsage.skeleton.gate 1 = fun (u : Row 1) (θ : Row 1) => eg u 0 * Real.exp (-θ 0) := by
      funext u θ
      exact exp_gate_one u θ
    rw [e]
    exact polyJet_mul (k := 1) (α := fun u => eg u 0) (G := fun s => Real.exp (-s)) (G' := fun s => -Real.exp (-s))
      (T := Ioi (-1)) (B := Real.exp 1) (measurable_eg _ _) (polyBounded_eg 0)
      (Real.measurable_exp.comp measurable_neg) (Real.measurable_exp.comp measurable_neg).neg
      (fun s hs => by
        have h : Real.exp (-s) ≤ Real.exp 1 := Real.exp_le_exp.2 (by linarith [Set.mem_Ioi.1 hs])
        rw [abs_neg, abs_of_pos (Real.exp_pos _)]
        exact ⟨h, h⟩)
      fun b r hr hT => acPair_exp b hr (hT (Set.left_mem_Icc.2 (by linarith)))

/-- The gate has no polynomial θ-jet on the whole scalar space: its value at scalar `-s` is `exp s`. -/
theorem exp_gate_not_polyJet : ¬ PolyJet Set.univ (expUsage.skeleton.gate 1) := by
  rintro ⟨A, d, e, -, Γ, hT⟩
  have hbig : ∀ᶠ s : ℝ in atTop, A * 2 ^ d * (2 + s) ^ e < Real.exp s := by
    have h := ((Real.tendsto_exp_div_pow_atTop e).comp
      (tendsto_atTop_add_const_left atTop 2 tendsto_id)).eventually_gt_atTop (A * 2 ^ d * Real.exp 2)
    filter_upwards [h, eventually_ge_atTop 0] with s hs hs0
    have hp : 0 < (2 + s) ^ e := by positivity
    simp only [Function.comp, id] at hs
    rw [lt_div_iff₀ hp, Real.exp_add] at hs
    nlinarith [Real.exp_pos 2]
  obtain ⟨s, hs, hs0⟩ := (hbig.and (eventually_ge_atTop 0)).exists
  have hJ := hT (fun _ => -s) 1 one_pos le_rfl (Set.subset_univ _)
  have hg := hJ.growth (fun _ => 1) (base 1) (fun _ => -s) (by simp)
  rw [congrFun (hJ.at_base _) _, exp_gate_one] at hg
  have hu : ‖(fun _ : Fin 1 => (1 : ℝ))‖ = 1 := by simp
  have hc : ‖(fun _ : Fin 1 => -s)‖ = s := by simp [abs_of_nonneg hs0]
  have h1 : eg (fun _ : Fin 1 => (1 : ℝ)) 0 = 1 := by simp [eg]
  simp only [h1, one_mul, hu, hc, neg_neg, abs_of_pos (Real.exp_pos s)] at hg
  norm_num at hg
  linarith

lemma exp_borel : expUsage.skeleton.jointBorel 2 :=
  ⟨⟨fun k hk => (exp_gate_jet k hk).measurable, borel.1.2⟩, fun _ => trivial⟩

theorem exp_admissible : Admissible expUsage 2 where
  borel := exp_borel
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · change expUsage.skeleton.gate 1 u θ = expUsage.skeleton.gate 1 v θ
      rw [exp_gate_one, exp_gate_one]
      have := h 0 (by simp [expUsage, rmsUsage])
      simp [eg, this]
  map_bdd _ _ h := nomatch h
  simple := rms_admissible.simple

/-- The population scalar is a mean square, so it is nonnegative at every step. -/
lemma exp_thetaStar_nonneg (n : PosProfile Bool) (k : ℕ) : 0 ≤ thetaStar expUsage n k 0 := by
  change 0 ≤ (expUsage.skeleton.pop (moving expUsage n) k).θ 0
  by_cases hk : 1 ≤ k
  · rw [windowPopulation_slot_preserved (moving expUsage n) hk 0 (show expUsage.skeleton.time 0 ≤ 1 from le_rfl),
      windowPopulation_instruction (P := expUsage.skeleton) (moving expUsage n) 0 (k := 1) rfl]
    exact integral_nonneg fun _ => sq_nonneg _
  · rw [windowPopulation_future_zero (moving expUsage n) 0 (not_le.1 hk)]

/-- The jets are local: every centre has a nonnegative scalar, inside the domain of the jets. -/
theorem exp_localJets {R : WithTop ℝ} : LocalJets expUsage 2 R := by
  have hc (j : ℕ) : centres expUsage 2 R j ⊆ expDomain := fun θ hθ => by
    have hT : centres expUsage 2 R j ⊆ {θ : Row 1 | 0 ≤ θ 0} :=
      closure_minimal (by
        rintro _ ⟨n, -, rfl⟩
        exact exp_thetaStar_nonneg n j)
        (isClosed_le continuous_const (continuous_apply 0))
    show (-1 : ℝ) < θ 0
    exact lt_of_lt_of_le (by norm_num) (hT hθ)
  exact ⟨fun k hk => ⟨expDomain, isOpen_expDomain.mem_nhdsSet.2 (iUnion₂_subset fun j _ => hc j),
    exp_gate_jet k hk⟩, fun ℓ ψ h => ⟨univ, univ_mem, moment_jet ℓ ψ h⟩⟩

theorem exp_mapsCont {R : WithTop ℝ} : MapsCont expUsage 2 R := fun _ _ h => nomatch h

lemma exp_gate_eq_zero_iff {k : ℕ} (hk : k < 2) (u : Row k) (θ θ' : Row 1) :
    expUsage.skeleton.gate k u θ = 0 ↔ expUsage.skeleton.gate k u θ' = 0 := by
  interval_cases k
  · simp [exp_gate_zero]
  · simp [exp_gate_one, (Real.exp_pos _).ne']

/-- The hypotheses of `dyck_feedback_rate` hold at the usage, whose gate has no polynomial θ-jet on the whole scalar
space: the program is admissible, its jets are local, its scalar is the mean square of the first row coordinate, the
gate depends on it, and every gate is inactive or active. Every Dyck region of radius at least one contains the
constant profile of every positive width. -/
theorem exp_usage_witness : Admissible expUsage 2 ∧ (∀ ℓ : Fin 1, expUsage.skeleton.time ℓ ≤ 2) ∧
    (∀ R : ℝ, LocalJets expUsage 2 R ∧ MapsCont expUsage 2 R ∧ Dich expUsage 2 R) ∧
    (∀ R : ℝ, 1 ≤ R → ∀ (w : ℕ) (hw : 0 < w), (⟨fun _ => w, fun _ => hw⟩ : PosProfile Bool) ∈
      DyckRegion expUsage 2 R) ∧
    (∃ (u θ θ' : Row 1), expUsage.skeleton.gate 1 u θ ≠ expUsage.skeleton.gate 1 u θ') ∧
    ¬ PolyJet Set.univ (expUsage.skeleton.gate 1) :=
  ⟨exp_admissible, fun _ => Nat.le_succ 1, fun _ => ⟨exp_localJets, exp_mapsCont,
    dich_of_zero_iff fun _ hk u θ θ' => exp_gate_eq_zero_iff hk u θ θ'⟩,
    fun _ hR w hw => const_mem_dyckRegion expUsage (WithTop.coe_le_coe.2 hR) w hw,
    ⟨fun _ => 1, fun _ => 0, fun _ => 1, by
      rw [exp_gate_one, exp_gate_one]
      intro h
      have e : eg (fun _ : Fin 1 => (1 : ℝ)) 0 = 1 := by simp [eg]
      rw [e, one_mul, one_mul] at h
      exact absurd (Real.exp_injective h) (by norm_num)⟩, exp_gate_not_polyJet⟩

end Usage

end TensorEngine.DyckTracking
