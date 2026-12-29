import TensorEngine.Proofs.BorelFeedback.VarDim.ReturnPopulation
import TensorEngine.Proofs.DyckTracking.FeedbackWitness
import TensorEngine.Proofs.DyckTracking.JetPull
import TensorEngine.Proofs.DyckTracking.Theorem

/-! A mean square feeds a square-root map with a jump away from the centre. The transposed use reads its output. -/

open MeasureTheory ProbabilityTheory Set Real Filter
open scoped Topology

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable (c : ℝ)

/-- The cusp may be at the population input (c = 1); the unit jump is always at 2. -/
def sqrtMap (x : Row 1) : ℝ := √|x 0 - c| + if x 0 < 2 then 0 else 1

private lemma continuous_root : Continuous fun x : Row 1 => √|x 0 - c| :=
  (continuous_abs.comp ((continuous_apply 0).sub continuous_const)).sqrt

lemma measurable_sqrtMap : Measurable (sqrtMap c) :=
  (continuous_root c).measurable.add (Measurable.ite (measurableSet_lt (measurable_pi_apply 0) measurable_const)
    measurable_const measurable_const)

lemma sqrtMap_locBdd : LocBdd (sqrtMap c) := by
  intro x
  refine ⟨{y | √|y 0 - c| < √|x 0 - c| + 1},
    (isOpen_lt (continuous_root c) continuous_const).mem_nhds (by simp), √|x 0 - c| + 2, fun y hy => ?_⟩
  change √|y 0 - c| < √|x 0 - c| + 1 at hy
  unfold sqrtMap
  split_ifs
  all_goals rw [abs_of_nonneg (by positivity)]
  all_goals linarith

lemma sqrtMap_continuousAt : ContinuousAt (sqrtMap c) (fun _ => 1) := by
  refine (continuous_root c).continuousAt.congr_of_eventuallyEq ?_
  filter_upwards [(isOpen_lt (continuous_apply 0) continuous_const).mem_nhds
    (show (fun _ : Fin 1 => (1 : ℝ)) ∈ {y | y 0 < 2} by norm_num)] with y hy
  simp [sqrtMap, show y 0 < 2 from hy]

lemma sqrtMap_jump : ¬ ContinuousAt (sqrtMap c) (fun _ => 2) := by
  intro h
  have he : Tendsto (fun t : ℝ => fun _ : Fin 1 => t) (𝓝[<] 2) (𝓝 fun _ => 2) :=
    (continuous_pi fun _ => continuous_id).continuousWithinAt
  have ht : Tendsto (fun t => sqrtMap c (fun _ => t)) (𝓝[<] (2 : ℝ)) (𝓝 (√|2 - c|)) := by
    refine ((continuous_root c).continuousAt.tendsto.comp he).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    simp [sqrtMap, show t < 2 from ht]
  have := tendsto_nhds_unique (h.tendsto.comp he) ht
  simp [sqrtMap] at this

lemma not_continuous_sqrtMap : ¬ Continuous (sqrtMap c) := fun h => sqrtMap_jump c h.continuousAt

/-- Even at the centre when c = 1, right increments dominate a square root. -/
lemma sqrtMap_increment (t : ℝ) (ht : 0 < t) :
    √t ≤ sqrtMap c (fun _ => c + t) - sqrtMap c (fun _ => c) := by
  simp only [sqrtMap, add_sub_cancel_left, sub_self, abs_zero, Real.sqrt_zero, abs_of_pos ht]
  split_ifs
  all_goals linarith

/-- Both scalars are evaluated after the forward use, before the transpose. -/
def sqrtProgram : Program (Fin 2) 1 2 where
  mat _ := 0
  tr k := decide (k = 1)
  source _ := 0
  target _ := 1
  time _ := 1
  ordered := fun _ _ _ => le_rfl
  scalar j := match j with
    | ⟨0, _⟩ => .moment fun x => eg x.1 0 ^ 2
    | ⟨1, _⟩ => .map (sqrtMap c)
  φ k x := if h : 1 ≤ k then eg x.1 0 * rmsScale (x.2 ⟨1, h⟩) else 1
  momentClass _ := 1

def sqrtUsage : Usage (Fin 2) 1 2 where
  skeleton := sqrtProgram c
  reads := rmsUsage.reads
  causal k j hj := by
    by_cases hk : k = 1
    · obtain rfl : j = 0 := by simpa [rmsUsage, hk] using hj
      subst k
      exact ⟨by decide, rfl⟩
    · simp [rmsUsage, hk] at hj

lemma sqrt_gate_one (u : Row 1) (θ : Row 2) :
    (sqrtUsage c).skeleton.gate 1 u θ = u 0 * rmsScale (θ 1) := rfl

/-- Changing only the mapped slot changes the gate, even for arbitrarily small increases from the cusp. -/
lemma sqrt_gate_drop (t : ℝ) (ht : 0 < t) (a : ℝ) :
    (sqrtUsage c).skeleton.gate 1 1 ![a, sqrtMap c (fun _ => c + t)] <
      (sqrtUsage c).skeleton.gate 1 1 ![a, sqrtMap c (fun _ => c)] := by
  have h0 : 0 ≤ sqrtMap c (fun _ => c) := by
    unfold sqrtMap
    split_ifs
    all_goals positivity
  have hlt := sub_pos.mp ((Real.sqrt_pos.mpr ht).trans_le (sqrtMap_increment c t ht))
  have h1 := h0.trans hlt.le
  simp only [sqrt_gate_one, Pi.one_apply, Matrix.cons_val_one, Matrix.cons_val_zero, one_mul, rmsScale,
    max_eq_left h0, max_eq_left h1]
  exact (inv_lt_inv₀ (by positivity) (by positivity)).2
    (Real.sqrt_lt_sqrt (by positivity) (by gcongr))

lemma sqrt_gate_jet : ∀ k < 2, PolyJet Set.univ ((sqrtUsage c).skeleton.gate k) := by
  intro k hk
  interval_cases k
  · exact polyJet_const 1
  · have hi : StrictMono (fun _ : Fin 1 => (1 : Fin 2)) := fun i j hij =>
      absurd (Subsingleton.elim i j) hij.ne
    have e : (sqrtUsage c).skeleton.gate 1 =
        fun u (θ : Row 2) => rmsUsage.skeleton.gate 1 u (fun _ => θ 1) := by
      funext u θ
      rw [sqrt_gate_one, gate_one]
      rfl
    rw [e]
    exact (gate_jet 1 (by decide)).pull hi

theorem sqrt_localJets {R : WithTop ℝ} : LocalJets (sqrtUsage c) 2 R := by
  refine .of_univ (sqrt_gate_jet c) ?_
  intro ℓ ψ h
  fin_cases ℓ
  · exact moment_jet 0 ψ h
  · exact absurd h (by simp [sqrtUsage, sqrtProgram])

theorem sqrt_admissible : Admissible (sqrtUsage c) 2 where
  borel := by
    refine ⟨⟨fun k hk => (sqrt_gate_jet c k hk).measurable, fun j => ?_⟩, fun j => ?_⟩
    · fin_cases j
      · exact ((measurable_pi_apply (0 : Fin 1)).comp measurable_fst).pow_const 2
      · trivial
    · fin_cases j
      · trivial
      · exact measurable_sqrtMap c
  reads k hk θ u v h := by
    interval_cases k
    · rfl
    · rw [gate, gate, sqrt_gate_one, sqrt_gate_one, h 0 (by simp [sqrtUsage, rmsUsage])]
  map_bdd ℓ Φ h := by
    fin_cases ℓ
    · exact absurd h (by simp [sqrtUsage, sqrtProgram])
    · change BorelFeedback.Scalar.map (sqrtMap c) = BorelFeedback.Scalar.map Φ at h
      obtain rfl := BorelFeedback.Scalar.map.inj h
      exact sqrtMap_locBdd c
  simple := rms_admissible.simple

theorem sqrt_dich {R : WithTop ℝ} : Dich (sqrtUsage c) 2 R := by
  refine dich_of_zero_iff fun k hk u θ θ' => ?_
  interval_cases k
  · rfl
  · simp [gate, sqrt_gate_one, (rmsScale_pos _).ne']

theorem sqrt_not_polyMaps : ¬ PolyMaps (sqrtUsage c) := by
  intro h
  obtain ⟨A, e, -, -, hl⟩ := h 1 (sqrtMap c) rfl
  exact not_continuous_sqrtMap c (Limits.PseudoLipschitz.continuous (L := A) (p := e) hl)

/-- The forward column is standard Gaussian. Its mean square is one at every profile. -/
lemma sqrt_moment (n : PosProfile (Fin 2)) : thetaStar (sqrtUsage c) n 1 0 = 1 := by
  let p := moving (sqrtUsage c) n
  change ((sqrtUsage c).skeleton.pop p 1).θ 0 = 1
  rw [windowPopulation_instruction (P := (sqrtUsage c).skeleton) p 0 (k := 1) rfl]
  change ∫ u : Row 1, u 0 ^ 2 ∂((sqrtUsage c).skeleton.pop p 1).law = 1
  rw [first_unit_integral _ p (fun _ => rfl) rfl ((measurable_pi_apply 0).pow_const 2)]
  exact integral_sq_std

private lemma prior_one (θ : Row 2) : BorelFeedback.prior 1 θ = fun _ => θ 0 := by
  funext j
  change Fin 1 at j
  obtain rfl : j = 0 := Subsingleton.elim _ _
  rfl

lemma sqrt_prior (n : PosProfile (Fin 2)) :
    BorelFeedback.prior 1 (thetaStar (sqrtUsage c) n 1) = fun _ => 1 := by
  rw [prior_one, sqrt_moment]

lemma sqrt_thetaStar (n : PosProfile (Fin 2)) {k : ℕ} (hk : 1 ≤ k) :
    thetaStar (sqrtUsage c) n k = ![1, √|1 - c|] := by
  let p := moving (sqrtUsage c) n
  funext j
  change ((sqrtUsage c).skeleton.pop p k).θ j = _
  rw [windowPopulation_slot_preserved p hk j (show (sqrtUsage c).skeleton.time j ≤ 1 from le_rfl)]
  fin_cases j
  · exact sqrt_moment c n
  · change ((sqrtUsage c).skeleton.pop p 1).θ 1 = √|1 - c|
    rw [windowPopulation_instruction (P := (sqrtUsage c).skeleton) p 1 (k := 1) rfl]
    change sqrtMap c (BorelFeedback.prior 1 (thetaStar (sqrtUsage c) n 1)) = √|1 - c|
    rw [sqrt_prior]
    norm_num [sqrtMap]

theorem sqrt_mapsCont {R : WithTop ℝ} : MapsCont (sqrtUsage c) 2 R := by
  intro ℓ Φ h x hx
  fin_cases ℓ
  · exact absurd h (by simp [sqrtUsage, sqrtProgram])
  · change BorelFeedback.Scalar.map (sqrtMap c) = BorelFeedback.Scalar.map Φ at h
    obtain rfl := BorelFeedback.Scalar.map.inj h
    have hsub : mapCentres (sqrtUsage c) 2 R 1 ⊆ {fun _ => 1} := by
      refine closure_minimal ?_ isClosed_singleton
      rintro _ ⟨n, -, rfl⟩
      exact sqrt_prior c n
    obtain rfl := Set.mem_singleton_iff.mp (hsub hx)
    exact sqrtMap_continuousAt c

/-- The root has polynomial growth and the jump costs at most one. -/
theorem sqrt_mapsCtl {ι : Type} {ρ : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i) : MapsCtl (sqrtUsage c) ρ := by
  intro ℓ Φ hs
  fin_cases ℓ
  · exact absurd hs (by simp [sqrtUsage, sqrtProgram])
  obtain rfl := BorelFeedback.Scalar.map.inj (show BorelFeedback.Scalar.map (sqrtMap c) = .map Φ from hs)
  intro x hx
  have hd : Ctl ρ fun i => |x i 0 - c| := (hx.add h1 (Ctl.const ρ |c|)).mono fun i => by
    rw [abs_abs]
    exact (abs_sub _ _).trans ((add_le_add_left ((Real.norm_eq_abs _).symm.trans_le
      (norm_le_pi_norm (x i) 0)) _).trans (le_abs_self _))
  refine ((hd.sqrt h1 fun _ => abs_nonneg _).add h1 (Ctl.const ρ 1)).mono fun i => ?_
  rw [abs_abs, sqrtMap]
  refine le_trans ?_ (le_abs_self _)
  split_ifs
  all_goals rw [abs_of_nonneg (by positivity)]
  all_goals linarith

/-- The jump is at distance one from the population input, even if the radius reaches it. -/
theorem sqrt_mapsLipAt {ι : Type} (hc : c ≠ 1) (N : ι → PosProfile (Fin 2)) (r : ι → ℝ) :
    MapsLipAt (sqrtUsage c) N r := by
  intro ℓ Φ hs
  fin_cases ℓ
  · exact absurd hs (by simp [sqrtUsage, sqrtProgram])
  obtain rfl := BorelFeedback.Scalar.map.inj (show BorelFeedback.Scalar.map (sqrtMap c) = .map Φ from hs)
  refine ⟨(√|1 - c|)⁻¹ + 1, 0, by positivity, ?_⟩
  intro i y x _
  have hx : x = fun _ => 1 := sqrt_prior c (N i)
  rw [hx, pow_zero, mul_one, add_mul, one_mul, sqrtMap, sqrtMap, ite_eq_left (by norm_num : (1 : ℝ) < 2),
    add_zero, add_sub_right_comm]
  have hd : |y 0 - 1| ≤ ‖y - fun _ => 1‖ :=
    (Real.norm_eq_abs _).symm.trans_le (norm_le_pi_norm (y - fun _ => 1) 0)
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [inv_mul_eq_div]
    refine (Rates.abs_sqrt_sub_le (abs_nonneg _) (abs_pos.mpr (sub_ne_zero.mpr hc.symm))).trans
      (div_le_div_of_nonneg_right ?_ (Real.sqrt_nonneg _))
    exact (abs_abs_sub_abs_le_abs_sub _ _).trans (by rwa [sub_sub_sub_cancel_right])
  · split_ifs with h
    · simp
    rw [abs_one]
    exact (show 1 ≤ y 0 - 1 by linarith).trans ((le_abs_self _).trans hd)

private lemma sqrt_cusp {A r : ℝ} {e : ℕ} (hA : 0 ≤ A) (hr : 0 < r)
    (hl : ∀ y : Row 1, ‖y - 1‖ ≤ r →
      |sqrtMap 1 y - sqrtMap 1 1| ≤ A * (1 + ‖y‖ + ‖(1 : Row 1)‖) ^ e * ‖y - 1‖) : False := by
  let B := A * 4 ^ e
  have hB : 0 ≤ B := by positivity
  let t := min (√r) (1 / (B + 1))
  have ht : 0 < t := by positivity
  have htB : t * (B + 1) ≤ 1 := (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
  have ht1 : t ≤ 1 := by nlinarith
  have htr : t ^ 2 ≤ r := (pow_le_pow_left₀ ht.le (min_le_left _ _) 2).trans_eq (Real.sq_sqrt hr.le)
  let y : Row 1 := fun _ => 1 + t ^ 2
  have hd : ‖y - 1‖ = t ^ 2 := by
    rw [show y - 1 = fun _ => t ^ 2 by
      ext
      simp [y]]
    simp
  have hy : ‖y‖ ≤ 2 := (norm_le_norm_add_norm_sub' y 1).trans (by
    rw [hd, norm_one]
    nlinarith)
  have h := (sqrtMap_increment 1 (t ^ 2) (by positivity)).trans
    ((le_abs_self _).trans (hl y (hd.trans_le htr)))
  rw [hd, Real.sqrt_sq ht.le, norm_one] at h
  have h' : t ≤ B * t ^ 2 := h.trans (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hA) (sq_nonneg _))
  nlinarith [mul_le_mul_of_nonneg_right htB ht.le, sq_pos_of_pos ht]

/-- Exactly the cusp at the population input obstructs a slope bound on a positive-radius box. -/
theorem sqrt_mapsLipAt_iff {ι : Type} (N : ι → PosProfile (Fin 2)) (r : ι → ℝ) :
    MapsLipAt (sqrtUsage c) N r ↔ c ≠ 1 ∨ ∀ i, r i ≤ 0 := by
  constructor
  · intro h
    by_cases hc : c = 1
    · subst c
      obtain ⟨A, e, hA, hl⟩ := h 1 (sqrtMap 1) rfl
      refine Or.inr fun i => le_of_not_gt fun hr => sqrt_cusp (e := e) hA hr fun y => ?_
      have he := hl i y
      simp only [show (sqrtUsage 1).skeleton.time 1 = 1 from rfl, sqrt_prior] at he
      exact he
    · exact Or.inl hc
  · rintro (hc | hr)
    · exact sqrt_mapsLipAt c hc N r
    intro ℓ Φ _
    refine ⟨0, 0, le_rfl, ?_⟩
    intro i y x hy
    rw [sub_eq_zero.mp (norm_le_zero_iff.mp (hy.trans (hr i)))]
    simp

/-- The gate on a finite sample uses the map of the empirical mean square, not its population value. -/
lemma sqrt_sample_gate (n : PosProfile (Fin 2)) (G : Fin (Width n) → Row 1) (u : Row 1) :
    (sqrtUsage c).skeleton.gate 1 u ((sqrtUsage c).skeleton.scalars n G) =
      u 0 * rmsScale (sqrtMap c (fun _ => winAvg (n.1 1) fun i => G i 0 ^ 2)) := by
  let P := (sqrtUsage c).skeleton
  have hs (j : Fin 2) := windowScalars_instruction (P := P) n (fun _ => none) G j (show P.time j ≤ 1 from le_rfl)
  have h0 : P.scalars n G 0 = winAvg (n.1 1) fun i => G i 0 ^ 2 := hs 0
  have h1 : P.scalars n G 1 = sqrtMap c (BorelFeedback.prior 1 (P.scalars n G)) := hs 1
  rw [sqrt_gate_one, h1, prior_one, h0]
  rfl

/-- The transpose mean is its Stein ratio times the normaliser at the mapped centre. -/
lemma sqrt_realLimit (n : PosProfile (Fin 2)) :
    (sqrtUsage c).skeleton.realLimit (moving (sqrtUsage c) n) 0 (fun x : Row 2 × Row 2 => x.1 1) =
      (sqrtUsage c).edgeRatio 1 n * rmsScale (√|1 - c|) := by
  let P := (sqrtUsage c).skeleton
  let p := moving (sqrtUsage c) n
  let a := rmsScale (√|1 - c|)
  have hg : FrozenAt (sqrtUsage c) 2 n :=
    (sqrt_localJets c (R := ⊤)).frozenPoly n (fun _ _ _ _ => le_top)
  have hf (u : Row 1) : P.freeze p 1 u = u 0 * a := by
    change (sqrtUsage c).skeleton.gate 1 u (thetaStar (sqrtUsage c) n 1) = _
    rw [sqrt_gate_one, sqrt_thetaStar c n le_rfl]
    rfl
  have hB := (sqrt_admissible c).borel
  obtain ⟨-, hq, hm⟩ := unit_return_gate (p := p) (g := fun z => z * a) hB hg (by decide)
    (by rfl) (fun _ => rfl) hf (measurable_id.mul_const a) rfl
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB (by decide)
  change (∫ u : Row 2, u 1 ∂(P.pop p 2).law) = _
  refine (last_integral hB (by decide : 1 < 2) hm hq measurable_id).trans ?_
  have hi : Integrable (fun z : ℝ => z) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp)).integrable (by norm_num)
  have hza : (∫ z, z * (z * a) ∂gaussianReal 0 1) = a := by
    simp only [← mul_assoc, ← sq, integral_mul_const, integral_sq_std, one_mul]
  simp only [id, hza]
  rw [integral_add (integrable_const _) (hi.const_mul _), integral_const, probReal_univ, one_smul,
    integral_const_mul, integral_id_gaussianReal, mul_zero, add_zero]
  change (sqrtUsage c).edgeRatio 1 n * 1 * a = _
  rw [mul_one]

/-- Every-order tracking of the transposed output and both scalars despite a jump in the feedback map. -/
theorem sqrt_usage_witness :
    Admissible (sqrtUsage c) 2 ∧ (∀ ℓ, (sqrtUsage c).skeleton.time ℓ ≤ 2) ∧
    (∀ R : ℝ, LocalJets (sqrtUsage c) 2 R ∧ MapsCont (sqrtUsage c) 2 R ∧ Dich (sqrtUsage c) 2 R) ∧
    (∀ R : ℝ, 1 ≤ R → ∀ (w : ℕ) (hw : 0 < w), (⟨fun _ => w, fun _ => hw⟩ : PosProfile (Fin 2)) ∈
      DyckRegion (sqrtUsage c) 2 R) ∧
    (∀ n, thetaStar (sqrtUsage c) n 1 = ![1, √|1 - c|]) ∧
    (∀ n : PosProfile (Fin 2), ∀ (G : Fin (Width n) → Row 1) (u : Row 1),
      (sqrtUsage c).skeleton.gate 1 u ((sqrtUsage c).skeleton.scalars n G) =
        u 0 * rmsScale (sqrtMap c (fun _ => winAvg (n.1 1) fun i => G i 0 ^ 2))) ∧
    (∀ t : ℝ, 0 < t → √t ≤ sqrtMap c (fun _ => c + t) - sqrtMap c (fun _ => c) ∧
      ∀ a : ℝ, (sqrtUsage c).skeleton.gate 1 1 ![a, sqrtMap c (fun _ => c + t)] <
        (sqrtUsage c).skeleton.gate 1 1 ![a, sqrtMap c (fun _ => c)]) ∧
    ¬ ContinuousAt (sqrtMap c) (fun _ => 2) ∧ ¬ Continuous (sqrtMap c) ∧ ¬ PolyMaps (sqrtUsage c) ∧
    (∀ {ι : Type} {ρ : ι → ℝ}, (∀ i, 1 ≤ ρ i) → MapsCtl (sqrtUsage c) ρ) ∧
    (∀ {ι : Type} (N : ι → PosProfile (Fin 2)) (r : ι → ℝ),
      MapsLipAt (sqrtUsage c) N r ↔ c ≠ 1 ∨ ∀ i, r i ≤ 0) ∧
    ∀ R ε : ℝ, 0 < ε → ∀ s : ℕ, ∃ B : ℝ, 0 ≤ B ∧ ∀ n ∈ DyckRegion (sqrtUsage c) 2 R,
      matsLaw 1 (Width n) {W |
        ε ≤ |(sqrtUsage c).skeleton.average .input n 0 (fun x : Row 2 × Row 2 => x.1 1) W -
          (sqrtUsage c).edgeRatio 1 n * rmsScale (√|1 - c|)| ∨
        ε ≤ ‖(sqrtUsage c).skeleton.parameters .input n 2 W - ![1, √|1 - c|]‖} ≤
          ENNReal.ofReal (B / (minDim n.val : ℝ) ^ s) := by
  have ht : ∀ ℓ, (sqrtUsage c).skeleton.time ℓ ≤ 2 := fun _ => Nat.le_succ 1
  refine ⟨sqrt_admissible c, ht, fun _ => ⟨sqrt_localJets c, sqrt_mapsCont c, sqrt_dich c⟩,
    fun _ hR w hw => const_mem_dyckRegion _ (WithTop.coe_le_coe.2 hR) w hw,
    fun n => sqrt_thetaStar c n le_rfl, sqrt_sample_gate c,
    fun t h => ⟨sqrtMap_increment c t h, sqrt_gate_drop c t h⟩,
    sqrtMap_jump c, not_continuous_sqrtMap c, sqrt_not_polyMaps c,
    fun h1 => sqrt_mapsCtl c h1, fun N r => sqrt_mapsLipAt_iff c N r, fun R ε hε s => ?_⟩
  have hJ : PolyJet Set.univ (fun (u : Row 2) (_ : Row 2) => u 1) :=
    polyJet_indep (measurable_pi_apply 1) (polyBounded_eg 1)
  obtain ⟨A, q, e, hJ⟩ := hJ
  obtain ⟨B, hB, h⟩ := dyck_feedback_rate (R := R) (sqrt_admissible c) (sqrt_localJets c)
    (sqrt_mapsCont c) (sqrt_dich c) ht 0 hε (fun _ x => x.1 1) ⟨A, q, e, Set.univ, univ_mem, fun _ _ => hJ⟩ s
  refine ⟨B, hB, fun n hn => ?_⟩
  simpa only [sqrt_realLimit, sqrt_thetaStar c n (by decide : 1 ≤ 2)] using h n hn

end TensorEngine.DyckTracking
