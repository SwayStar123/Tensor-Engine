import TensorEngine.Proofs.DyckTracking.FeedbackWitness
import TensorEngine.Proofs.DyckTracking.MapCont

/-! A usage whose gate is a polynomial θ-jet only locally: the gate `u_0 · exp θ` reads a constant scalar, so its
population scalars stay below one, where it has jets, while no polynomial bound in `θ` holds on the whole scalar
space. -/

open MeasureTheory Set Filter Real
open scoped Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

section Exp

/-- The scalars below two, where `exp` is bounded. -/
def expDomain : Set (Row 1) := {θ | θ 0 ∈ Iio 2}

lemma isOpen_expDomain : IsOpen expDomain :=
  isOpen_Iio.preimage (continuous_apply 0)

/-- `exp` is absolutely continuous along affine sections that stay below two. -/
lemma acPair_exp (b : ℝ) {r : ℝ} (hr : 0 < r) (hb : b + r < 2) :
    acPair (fun t => Real.exp (b + r * (2 * t - 1))) fun t => 2 * r * Real.exp (b + r * (2 * t - 1)) := by
  have hd (t : ℝ) : HasDerivAt (fun t : ℝ => Real.exp (b + r * (2 * t - 1))) (2 * r * Real.exp (b + r * (2 * t - 1))) t := by
    have h1 : HasDerivAt (fun t : ℝ => b + r * (2 * t - 1)) (2 * r) t :=
      ((((hasDerivAt_id t).const_mul 2).sub_const 1).const_mul r).const_add b |>.congr_deriv (by simp; ring)
    exact (h1.exp).congr_deriv (by ring)
  have hL : LipschitzOnWith (Real.toNNReal (2 * r * Real.exp 2)) (fun t => Real.exp (b + r * (2 * t - 1)))
      (Icc 0 1) := by
    refine (convex_Icc 0 1).lipschitzOnWith_of_nnnorm_deriv_le (fun t _ => (hd t).differentiableAt) fun t ht => ?_
    rw [(hd t).deriv, ← NNReal.coe_le_coe, coe_nnnorm, Real.norm_eq_abs, Real.coe_toNNReal _ (by positivity),
      abs_of_nonneg (by positivity)]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)
    nlinarith [ht.1, ht.2]
  refine acPair.of_hasDerivAt ?_ (Eventually.of_forall hd)
  rw [← uIcc_of_le (zero_le_one : (0 : ℝ) ≤ 1)] at hL
  exact hL.absolutelyContinuousOnInterval

end Exp

section Usage

/-- One matrix used forward, then transposed. The only scalar is the constant map one, and the transposed use reads
the first row coordinate through `exp` of it. -/
def expProgram : Program Bool 1 1 where
  mat _ := 0
  tr k := decide (k = 1)
  source _ := false
  target _ := true
  time _ := 1
  ordered := fun _ _ _ => le_rfl
  scalar _ := .map fun _ => 1
  φ k x := if k = 0 then 1 else eg x.1 0 * Real.exp (if h : 1 ≤ k then x.2 ⟨0, h⟩ else 0)
  momentClass _ := true

def expUsage : Usage Bool 1 1 where
  skeleton := expProgram
  reads k := if k = 1 then {0} else ∅
  causal := by
    intro k j hj
    by_cases hk : k = 1
    · obtain rfl : j = 0 := by simpa [hk] using hj
      subst hk
      exact ⟨by decide, rfl⟩
    · simp [hk] at hj

lemma exp_gate_zero (u : Row 0) (θ : Row 1) : expUsage.skeleton.gate 0 u θ = 1 := rfl

lemma exp_gate_one (u : Row 1) (θ : Row 1) : expUsage.skeleton.gate 1 u θ = eg u 0 * Real.exp (θ 0) := by
  have hm : expUsage.skeleton.mask (expUsage.skeleton.inputClass 1) u = u := by
    funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    rfl
  simp only [BorelFeedback.VarDim.Program.gate, hm]
  rfl

/-- Both gates have polynomial θ-jets on the scalars below two. -/
lemma exp_gate_jet : ∀ k < 2, PolyJet expDomain (expUsage.skeleton.gate k) := by
  intro k hk
  interval_cases k
  · have : PolyJet expDomain fun (_ : Row 0) (θ : Row 1) => (1 : ℝ) * 1 :=
      polyJet_mul (k := 0) (α := fun _ => 1) (G := fun _ => 1) (G' := fun _ => 0) (T := Iio 2) (B := 1)
        measurable_const (PolyBounded.const 1) measurable_const measurable_const (fun s _ => by simp)
        (fun b r _ _ => by simpa using acPair.const 1)
    have e : expUsage.skeleton.gate 0 = fun (u : Row 0) (θ : Row 1) => 1 * 1 := by
      funext u θ
      rw [exp_gate_zero, one_mul]
    rw [e]
    exact this
  · have : PolyJet expDomain fun (u : Row 1) (θ : Row 1) => eg u 0 * Real.exp (θ 0) :=
      polyJet_mul (k := 1) (α := fun u => eg u 0) (G := Real.exp) (G' := Real.exp) (T := Iio 2) (B := Real.exp 2)
        (measurable_eg _ _) (polyBounded_eg 0) Real.measurable_exp Real.measurable_exp
        (fun s hs => ⟨by rw [abs_of_pos (Real.exp_pos s)]; exact Real.exp_le_exp.2 hs.le,
          by rw [abs_of_pos (Real.exp_pos s)]; exact Real.exp_le_exp.2 hs.le⟩)
        fun b r hr hT => acPair_exp b hr (hT ⟨by linarith, le_rfl⟩)
    have e : expUsage.skeleton.gate 1 = fun (u : Row 1) (θ : Row 1) => eg u 0 * Real.exp (θ 0) := by
      funext u θ
      exact exp_gate_one u θ
    rw [e]
    exact this

/-- The gate has no polynomial θ-jet on the whole scalar space: its value at scalar `s` is `exp s`. -/
theorem exp_gate_not_polyJet : ¬ PolyJet Set.univ (expUsage.skeleton.gate 1) := by
  rintro ⟨A, d, e, -, Γ, hT⟩
  have hbig : ∀ᶠ s : ℝ in atTop, A * 2 ^ d * (2 + s) ^ e < Real.exp s := by
    have h := ((Real.tendsto_exp_div_pow_atTop e).comp (tendsto_atTop_add_const_left atTop 2 tendsto_id)).eventually_gt_atTop
      (A * 2 ^ d * Real.exp 2)
    filter_upwards [h, eventually_ge_atTop 0] with s hs hs0
    have hp : 0 < (2 + s) ^ e := by positivity
    simp only [Function.comp, id] at hs
    rw [lt_div_iff₀ hp, Real.exp_add] at hs
    nlinarith [Real.exp_pos 2]
  obtain ⟨s, hs, hs0⟩ := (hbig.and (eventually_ge_atTop 0)).exists
  have hJ := hT (fun _ => s) 1 one_pos le_rfl (Set.subset_univ _)
  have hg := hJ.growth (fun _ => 1) (base 1) (fun _ => s) (by simp)
  rw [congrFun (hJ.at_base _) _, exp_gate_one] at hg
  have hu : ‖(fun _ : Fin 1 => (1 : ℝ))‖ = 1 := by simp
  have hc : ‖(fun _ : Fin 1 => s)‖ = s := by simp [abs_of_nonneg hs0]
  have h1 : eg (fun _ : Fin 1 => (1 : ℝ)) 0 = 1 := by simp [eg]
  simp only [h1, one_mul, hu, hc, abs_of_pos (Real.exp_pos s)] at hg
  norm_num at hg
  linarith

lemma exp_borel : expUsage.skeleton.jointBorel 2 :=
  ⟨⟨fun k hk => (exp_gate_jet k hk).measurable, fun _ => trivial⟩, fun _ => measurable_const⟩

lemma exp_locBdd {m : ℕ} : LocBdd (fun _ : Row m => (1 : ℝ)) := fun _ =>
  ⟨univ, univ_mem, 1, fun _ _ => by simp⟩

theorem exp_admissible : Admissible expUsage 2 where
  borel := exp_borel
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · change expUsage.skeleton.gate 1 u θ = expUsage.skeleton.gate 1 v θ
      rw [exp_gate_one, exp_gate_one]
      have := h 0 (by simp [expUsage])
      simp [eg, this]
  map_bdd ℓ Φ h := by
    obtain rfl : ℓ = 0 := Subsingleton.elim _ _
    change BorelFeedback.Scalar.map (fun _ => (1 : ℝ)) = BorelFeedback.Scalar.map Φ at h
    obtain rfl := BorelFeedback.Scalar.map.inj h
    exact exp_locBdd
  simple a ha b hb hab := by
    simp only [Set.mem_Iio] at ha hb
    interval_cases a <;> interval_cases b <;> first | rfl | exact absurd hab (by decide)

/-- The constant scalar is one from step one on, zero before. -/
lemma exp_thetaStar_le (n : PosProfile Bool) (k : ℕ) : thetaStar expUsage n k 0 ≤ 1 := by
  change (expUsage.skeleton.pop (moving expUsage n) k).θ 0 ≤ 1
  by_cases hk : 1 ≤ k
  · rw [windowPopulation_slot_preserved (moving expUsage n) hk 0 (show expUsage.skeleton.time 0 ≤ 1 from le_rfl)]
    exact ((windowPopulation_instruction (P := expUsage.skeleton) (moving expUsage n) 0 (k := 1) rfl).trans rfl).le
  · rw [windowPopulation_future_zero (moving expUsage n) 0 (by simpa [expUsage, expProgram] using hk)]
    exact zero_le_one

/-- The jets are local: the gates read scalars below one at every region, inside the domain of the jets. -/
theorem exp_localJets {R : WithTop ℝ} : LocalJets expUsage 2 R := by
  have hc (j : ℕ) : centres expUsage 2 R j ⊆ expDomain := fun θ hθ => by
    have hT : centres expUsage 2 R j ⊆ {θ : Row 1 | θ 0 ≤ 1} :=
      closure_minimal (by rintro _ ⟨n, -, rfl⟩; exact exp_thetaStar_le n j)
        (isClosed_le (continuous_apply 0) continuous_const)
    have h1 : θ 0 ≤ 1 := hT hθ
    exact lt_of_le_of_lt h1 one_lt_two
  refine ⟨fun k hk => ⟨expDomain, isOpen_expDomain.mem_nhdsSet.2 ?_, exp_gate_jet k hk⟩, fun ℓ ψ h => ?_⟩
  · exact iUnion₂_subset fun j _ => hc j
  · exact absurd h (by simp [expUsage, expProgram])

theorem exp_mapsCont {R : WithTop ℝ} : MapsCont expUsage 2 R := fun ℓ Φ h x _ => by
  change BorelFeedback.Scalar.map (fun _ => (1 : ℝ)) = BorelFeedback.Scalar.map Φ at h
  obtain rfl := BorelFeedback.Scalar.map.inj h
  exact continuousAt_const

lemma exp_gate_eq_zero_iff {k : ℕ} (hk : k < 2) (u : Row k) (θ θ' : Row 1) :
    expUsage.skeleton.gate k u θ = 0 ↔ expUsage.skeleton.gate k u θ' = 0 := by
  interval_cases k
  · simp [exp_gate_zero]
  · simp [exp_gate_one, (Real.exp_pos _).ne']

/-- The hypotheses of `dyck_feedback_rate` hold at the usage, whose gate has no polynomial θ-jet on the whole scalar
space: the program is admissible, its jets are local, its scalar is a constant map, and every gate is inactive or
active. -/
theorem exp_usage_witness : Admissible expUsage 2 ∧ (∀ ℓ : Fin 1, expUsage.skeleton.time ℓ ≤ 2) ∧
    (∀ R : ℝ, LocalJets expUsage 2 R ∧ MapsCont expUsage 2 R ∧ Dich expUsage 2 R) ∧
    ¬ PolyJet Set.univ (expUsage.skeleton.gate 1) :=
  ⟨exp_admissible, fun _ => Nat.le_succ 1, fun _ => ⟨exp_localJets, exp_mapsCont,
    dich_of_zero_iff fun _ hk u θ θ' => exp_gate_eq_zero_iff hk u θ θ'⟩, exp_gate_not_polyJet⟩

end Usage

end TensorEngine.DyckTracking
