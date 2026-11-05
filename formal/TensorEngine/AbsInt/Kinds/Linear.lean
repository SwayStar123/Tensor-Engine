/- Local soundness of a linear op at init under `Pre.freshGaussianLinear`: the generated rule's exponent
   (claims.LINEAR_INIT_FORWARD, read through `forwardNode_ok` as in `forward_linear_init_sound`) and the executed op's
   exact second moment (`linear_init_forward_identity_holds`) on rows of any law from the node's own source,
   independent of the input by the sources, E ms(y) = k² s² n_in E ms(x), give the two-sided certificate `linearκ`; a
   fresh Gaussian row makes each output entry a Gaussian scale mixture (`hasLaw_gaussMix_of_indep`), which gives the
   law facts `linearLaw`. -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.ProductMeasure
import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import TensorEngine.AbsInt.Law
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.Linear
import TensorEngine.Proofs.Composition.Gaussian
import TensorEngine.Proofs.Linear
import TensorEngine.Proofs.RuleCheck.LangSound

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

/-- The rule's output exponent for a linear (or grouped) op at init: σ + fan_in/2 + x + factor
    (claims.LINEAR_INIT_FORWARD). -/
theorem linear_init_rule_val {op : OpInfo}
    (hk : ∃ rs, Gen.forwardRules op.kind = some rs ∧ rs.forward = Gen.linearForward) {js : List ℕ} {σ k x e : Exp}
    {mu g : Option Exp} {ctx : Ctx} (hng : pretrainedShape (some ⟨some σ, mu, g⟩) = false)
    (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (h : (forwardNode op js (some ⟨some σ, mu, g⟩) ctx).rule [x] = some e) :
    val A r e = val A r σ + val A r (fans op).1 / 2 + val A r x + val A r k := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  obtain ⟨rs, hrs, hlf⟩ := hk
  have heq : (forwardPrim op [x] (some ⟨some σ, mu, g⟩) ctx).run {}
      = (Claims.LINEAR_INIT_FORWARD.exponent [("sigma", σ), ("fan_in", (fans op).1), ("x", x), ("factor", k)]).run {} := by
    simp [forwardPrim_gen hrs, RuleSet.runForward, hlf, Gen.linearForward, hf, hcoh, nth, need]
  rw [heq] at hrun
  simp [Claims.LINEAR_INIT_FORWARD, Claim.exponent, Claim.termValue, StateT.run, StateT.lift] at hrun
  obtain ⟨rfl, -⟩ := hrun
  simp only [maxList, List.foldl_nil, Option.some.injEq] at hm
  subst hm
  simp
  ring

/-- The executed linear op's output mean square at `N`: integrable, and (output and input nonempty) of expectation
    E ms(y) = k² s² n_in E ms(x) (`linear_init_forward_identity_holds` per output entry). -/
theorem linear_ems {μ : Measure Ω} [IsProbabilityMeasure μ] {d m : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {kf s : ℝ → ℝ}
    {W : ℝ → Ω → ℕ → ℕ → ℝ} {N : ℝ} (hW : FreshRows μ d m v W s N) :
    Integrable (fun ω => ms (m N) (linearExec m d kf W N ω [v N ω])) μ ∧
      (0 < m N → 0 < d N → ems μ m (fun N ω => linearExec m d kf W N ω [v N ω]) N
        = kf N ^ 2 * s N ^ 2 * (d N * ems μ d v N)) := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  obtain ⟨hx, hrow⟩ := hW
  set Y : Fin (m N) → Ω → ℝ := fun i ω =>
    Ops.linear (kf N) (fun (i' : Fin (m N)) (l : Fin (d N)) => W N ω i' l) (fun l => v N ω l) i
  have hval : ∀ ω, ms (m N) (linearExec m d kf W N ω [v N ω]) = (∑ i, Y i ω ^ 2) / m N := fun ω => by
    rw [ms, Finset.sum_range]
    simp [linearExec, Y]
  have hYint : ∀ i, Integrable (fun ω => Y i ω ^ 2) μ := fun i => by
    obtain ⟨hWi, -, -, hind⟩ := hrow i
    have hpair := indepFun_pair_products (fun l ω => W N ω i l) (fun l ω => v N ω l) hind
    have hsum : Integrable (fun ω => ∑ l : Fin (d N), ∑ l' : Fin (d N),
        (W N ω i l * W N ω i l') * (v N ω l * v N ω l')) μ :=
      integrable_finsetSum _ fun l _ => integrable_finsetSum _ fun l' _ =>
        (hpair l l').integrable_mul ((hWi l).integrable_mul (hWi l')) ((hx l).integrable_mul (hx l'))
    refine (hsum.mul_const (kf N ^ 2)).congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [Y, Ops.linear_apply]
    rw [mul_pow, sq (∑ _ : Fin (d N), _), Finset.sum_mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun l' _ => by ring
  refine ⟨(integrable_finsetSum _ fun i _ => hYint i).div_const _ |>.congr
    (Filter.Eventually.of_forall fun ω => (hval ω).symm), fun hm hn => ?_⟩
  have hY : ∀ i, ∫ ω, Y i ω ^ 2 ∂μ = kf N ^ 2 * (s N ^ 2 * ∑ l : Fin (d N), ∫ ω, v N ω l ^ 2 ∂μ) := fun i =>
    linear_init_forward_identity_holds (m N) (d N) (kf N) (s N) (fun i' l ω => W N ω i' l) (fun l ω => v N ω l) i
      (hrow i).1 hx (hrow i).2.1 (hrow i).2.2.1 (hrow i).2.2.2
  have hin : ems μ d v N = (∑ l : Fin (d N), ∫ ω, v N ω l ^ 2 ∂μ) / d N := by
    simp only [ems, ms, Finset.sum_range]
    rw [integral_div, integral_finsetSum _ fun l _ => (hx l).integrable_sq]
  have hm0 : (m N : ℝ) ≠ 0 := by positivity
  have hn0 : (d N : ℝ) ≠ 0 := by positivity
  rw [hin]
  simp only [ems]
  rw [integral_congr_ae (Filter.Eventually.of_forall hval), integral_div,
    integral_finsetSum _ fun i _ => hYint i]
  simp only [hY, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- The bounds of a fresh linear op's gain `kf² s² n` from those of its factors (`hb` as in
    `Pre.freshGaussianLinear`, at scales `Pf`, `Pσ`, `Pk`). -/
theorem linear_gain_bounds {C : LinearConsts} {kf s Pσ Pf Pk : ℝ} {n m : ℕ} (ha : 0 < C.a) (hsLo : 0 < C.sLo)
    (hPσ : 0 ≤ Pσ) (hPf : 0 < Pf)
    (hb : 0 < m ∧ C.a * Pf ≤ n ∧ (n : ℝ) ≤ C.b * Pf ∧ C.sLo * Pσ ≤ s ^ 2 ∧ s ^ 2 ≤ C.sHi * Pσ ∧ C.kLo * Pk ≤ kf ^ 2 ∧
      kf ^ 2 ≤ C.kHi * Pk) :
    0 < n ∧ kf ^ 2 * s ^ 2 * n ≤ C.b * C.sHi * C.kHi * (Pσ * Pf * Pk) ∧
      C.a * C.sLo * C.kLo * (Pσ * Pf * Pk) ≤ kf ^ 2 * s ^ 2 * n := by
  obtain ⟨-, hnlo, hnhi, hslo, hshi, hklo, hkhi⟩ := hb
  have h1 := mul_le_mul hkhi hshi (sq_nonneg _) ((sq_nonneg _).trans hkhi)
  refine ⟨by exact_mod_cast (by positivity : (0 : ℝ) < C.a * Pf).trans_le hnlo, ?_, ?_⟩
  · calc kf ^ 2 * s ^ 2 * n ≤ C.kHi * Pk * (C.sHi * Pσ) * (C.b * Pf) :=
          mul_le_mul h1 hnhi (Nat.cast_nonneg _) ((mul_nonneg (sq_nonneg _) (sq_nonneg _)).trans h1)
      _ = _ := by ring
  · calc C.a * C.sLo * C.kLo * (Pσ * Pf * Pk) = C.kLo * Pk * (C.sLo * Pσ) * (C.a * Pf) := by ring
      _ ≤ _ := mul_le_mul (mul_le_mul hklo hslo (by positivity) (sq_nonneg _)) hnlo (by positivity) (by positivity)

/-! ### A fresh Gaussian row against an independent input is a Gaussian mixture -/

/-- A weighted sum of independent standard Gaussians: `∑ a_j Z_j ~ N(0, ∑ a_j²)`. -/
theorem hasLaw_wsum {Ω' : Type*} [MeasurableSpace Ω'] {μ : Measure Ω'} [IsProbabilityMeasure μ] {n : ℕ}
    {Z : Fin n → Ω' → ℝ} (hZ : ∀ j, HasLaw (Z j) (gaussianReal 0 1) μ) (hind : iIndepFun Z μ) (a : Fin n → ℝ) :
    HasLaw (fun ω => ∑ j, a j * Z j ω) (gaussianReal 0 (∑ j, a j ^ 2).toNNReal) μ := by
  set X : Fin n → Ω' → ℝ := fun j ω => a j * Z j ω
  have hlaw : ∀ j, HasLaw (X j) (gaussianReal 0 (.mk (a j ^ 2) (sq_nonneg _) * 1)) μ := fun j => by
    simpa [X] using gaussianReal_const_mul (hZ j) (a j)
  have hindX : iIndepFun X μ := hind.comp (fun j x => a j * x) fun j => measurable_const_mul (a j)
  have hL2 : ∀ j, MemLp (X j) 2 μ := fun j => (hlaw j).hasGaussianLaw.memLp_two
  have hY := hindX.hasGaussianLaw_fun_sum fun j => (hlaw j).hasGaussianLaw
  have hmean : ∫ ω, ∑ j, X j ω ∂μ = 0 := by
    rw [integral_finsetSum _ fun j _ => (hL2 j).integrable one_le_two]
    exact Finset.sum_eq_zero fun j _ => by rw [(hlaw j).integral_eq, integral_id_gaussianReal]
  have hvar : Var[fun ω => ∑ j, X j ω; μ] = ∑ j, a j ^ 2 := by
    rw [show (fun ω => ∑ j, X j ω) = ∑ j, X j from (Finset.sum_fn _ _).symm,
      IndepFun.variance_sum (fun j _ => hL2 j) fun j _ j' _ h => hindX.indepFun h]
    simp [fun j => (hlaw j).variance_eq, variance_id_gaussianReal]
  exact ⟨hY.aemeasurable, by rw [hY.map_eq_gaussianReal, hmean, hvar]⟩

/-- **A fresh Gaussian linear map's output entry is a Gaussian mixture**: a standard Gaussian row `G`, scaled by `c`,
    against an input `X` independent of it has `c ∑ G_j X_j` of law `gaussMix ρ`, `ρ` the law of `c² ‖X‖²`
    (conditionally on `X`, `N(0, c² ‖X‖²)`). -/
theorem hasLaw_gaussMix_of_indep {μ : Measure Ω} [IsProbabilityMeasure μ] {n : ℕ} {G X : Ω → Fin n → ℝ}
    (hG : HasLaw G (Measure.pi fun _ => gaussianReal 0 1) μ) (hX : AEMeasurable X μ) (hind : IndepFun G X μ)
    (c : ℝ) :
    HasLaw (fun ω => ∑ j, c * G ω j * X ω j)
      (gaussMix (μ.map fun ω => (c ^ 2 * ∑ j, X ω j ^ 2).toNNReal)) μ := by
  set PG := Measure.pi fun _ : Fin n => gaussianReal 0 1
  have hGX := hind.hasLaw_prod hG (hasLaw_map hX)
  set F : (Fin n → ℝ) × (Fin n → ℝ) → ℝ := fun p => ∑ j, c * p.1 j * p.2 j
  have hF : Measurable F := by fun_prop
  set q : (Fin n → ℝ) → NNReal := fun x => (c ^ 2 * ∑ j, x j ^ 2).toNNReal
  have hq : Measurable q := by fun_prop
  have hcoord : iIndepFun (fun j (g : Fin n → ℝ) => g j) PG :=
    (iIndepFun_iff_hasLaw_pi_pi fun j => (measurePreserving_eval (fun _ => gaussianReal 0 1) j).hasLaw).mpr
      HasLaw.id
  refine ⟨hF.comp_aemeasurable hGX.aemeasurable, ?_⟩
  rw [show (fun ω => ∑ j, c * G ω j * X ω j) = F ∘ fun ω => (G ω, X ω) from rfl,
    ← AEMeasurable.map_map_of_aemeasurable (hGX.map_eq ▸ hF.aemeasurable) hGX.aemeasurable, hGX.map_eq,
    show (fun ω => q (X ω)) = q ∘ X from rfl, ← AEMeasurable.map_map_of_aemeasurable hq.aemeasurable hX]
  ext s hs
  rw [Measure.map_apply hF hs, Measure.prod_apply_symm (hF hs), gaussMix,
    Measure.bind_apply hs measurable_gaussianReal_var.aemeasurable,
    lintegral_map (f := fun v : NNReal => gaussianReal 0 v s)
      ((Measure.measurable_coe hs).comp measurable_gaussianReal_var) hq]
  refine lintegral_congr fun x => ?_
  have h := (hasLaw_wsum (Z := fun j (g : Fin n → ℝ) => g j)
    (fun j => (measurePreserving_eval (fun _ => gaussianReal 0 1) j).hasLaw) hcoord fun j => c * x j).map_eq
  have hqx : q x = (∑ j, (c * x j) ^ 2).toNNReal := by simp only [q, Finset.mul_sum, mul_pow]
  rw [hqx, ← h, Measure.map_apply (by fun_prop) hs]
  congr 1
  ext g
  simp only [Set.mem_preimage, F]
  rw [Finset.sum_congr rfl fun j _ => show c * g j * x j = c * x j * g j by ring]

/-- Integrals against the law of `f.toNNReal` (`f ≥ 0`) are integrals of `f`. -/
theorem lintegral_map_toNNReal {μ : Measure Ω} {f : Ω → ℝ} (hf : AEMeasurable f μ) (hf0 : ∀ ω, 0 ≤ f ω)
    {h : ℝ → ENNReal} (hh : Measurable h) :
    ∫⁻ t, h t ∂(μ.map fun ω => (f ω).toNNReal) = ∫⁻ ω, h (f ω) ∂μ := by
  rw [lintegral_map' (f := fun t : NNReal => h t) (g := fun ω => (f ω).toNNReal)
    (hh.comp measurable_coe_nnreal_real).aemeasurable
    (measurable_real_toNNReal.comp_aemeasurable hf)]
  simp only [Real.coe_toNNReal _ (hf0 _)]

/-- The mixing law of `f ≥ 0` with `f`, `f²` integrable: its mean and second moment are `E f`, `E f²`. -/
theorem mixLaw_moments {μ : Measure Ω} {f : Ω → ℝ} (hf0 : ∀ ω, 0 ≤ f ω) (h1 : Integrable f μ)
    (h2 : Integrable (fun ω => f ω ^ 2) μ) :
    ∫⁻ t, ENNReal.ofReal t ∂(μ.map fun ω => (f ω).toNNReal) = ENNReal.ofReal (∫ ω, f ω ∂μ) ∧
      ∫⁻ t, ENNReal.ofReal ((t : ℝ) ^ 2) ∂(μ.map fun ω => (f ω).toNNReal) = ENNReal.ofReal (∫ ω, f ω ^ 2 ∂μ) := by
  have h2' := lintegral_map_toNNReal h1.aemeasurable hf0 (h := fun x => ENNReal.ofReal (x ^ 2))
    (measurable_id.pow_const 2).ennreal_ofReal
  beta_reduce at h2'
  rw [lintegral_map_toNNReal h1.aemeasurable hf0 ENNReal.measurable_ofReal, h2']
  exact ⟨(ofReal_integral_eq_lintegral_ofReal h1 (Filter.Eventually.of_forall hf0)).symm,
    (ofReal_integral_eq_lintegral_ofReal h2 (Filter.Eventually.of_forall fun _ => sq_nonneg _)).symm⟩

/-- A fresh Gaussian row's output `Y = ∑ c G_j X_j` against an independent input: `E Y⁴ = 3 E (c² ‖X‖²)²`. -/
theorem lintegral_four_of_indep {μ : Measure Ω} [IsProbabilityMeasure μ] {n : ℕ} {G X : Ω → Fin n → ℝ}
    (hG : HasLaw G (Measure.pi fun _ => gaussianReal 0 1) μ) (hX : AEMeasurable X μ) (hind : IndepFun G X μ)
    (c : ℝ) :
    ∫⁻ ω, ENNReal.ofReal ((∑ j, c * G ω j * X ω j) ^ 4) ∂μ
      = ∫⁻ ω, ENNReal.ofReal (3 * (c ^ 2 * ∑ j, X ω j ^ 2) ^ 2) ∂μ := by
  have hq : AEMeasurable (fun ω => c ^ 2 * ∑ j, X ω j ^ 2) μ :=
    (by fun_prop : Measurable fun x : Fin n → ℝ => c ^ 2 * ∑ j, x j ^ 2).comp_aemeasurable hX
  have h := lintegral_map_toNNReal hq (fun ω => by positivity) (h := fun x => ENNReal.ofReal (3 * x ^ 2))
    ((measurable_id.pow_const 2).const_mul 3).ennreal_ofReal
  beta_reduce at h
  rw [(hasLaw_gaussMix_of_indep hG hX hind c).lintegral_comp (f := fun z => ENNReal.ofReal (z ^ 4))
    (measurable_id.pow_const 4).ennreal_ofReal.aemeasurable, lintegral_four_gaussMix, h]

/-- **The fourth moment of a fresh Gaussian linear map's output**: rows `G i` standard Gaussian, each independent of
    the input `X` of integrable `‖X‖⁴`; the output's mean square `(∑ Y_i²)/m` has an integrable square, of
    expectation at most `E (∑ Y_i⁴)/m = 3 c⁴ E ‖X‖⁴` (`ms² ≤` the average of the fourth powers). -/
theorem linear_q4_at {μ : Measure Ω} [IsProbabilityMeasure μ] {n m : ℕ} (hm : 0 < m) {G : Fin m → Ω → Fin n → ℝ}
    {X : Ω → Fin n → ℝ} (hG : ∀ i, HasLaw (G i) (Measure.pi fun _ => gaussianReal 0 1) μ) (hX : AEMeasurable X μ)
    (hind : ∀ i, IndepFun (G i) X μ) (c : ℝ) (hX4 : Integrable (fun ω => (∑ j, X ω j ^ 2) ^ 2) μ) :
    Integrable (fun ω => ((∑ i, (∑ j, c * G i ω j * X ω j) ^ 2) / m) ^ 2) μ ∧
      ∫ ω, ((∑ i, (∑ j, c * G i ω j * X ω j) ^ 2) / m) ^ 2 ∂μ ≤ 3 * c ^ 4 * ∫ ω, (∑ j, X ω j ^ 2) ^ 2 ∂μ := by
  set Y : Fin m → Ω → ℝ := fun i ω => ∑ j, c * G i ω j * X ω j
  have hR : Integrable (fun ω => 3 * (c ^ 2 * ∑ j, X ω j ^ 2) ^ 2) μ :=
    (hX4.const_mul (3 * c ^ 4)).congr (Filter.Eventually.of_forall fun ω => by ring)
  have hYm : ∀ i, AEMeasurable (Y i) μ := fun i => (hasLaw_gaussMix_of_indep (hG i) hX (hind i) c).aemeasurable
  have hY4 : ∀ i, Integrable (fun ω => Y i ω ^ 4) μ ∧
      ∫ ω, Y i ω ^ 4 ∂μ = 3 * c ^ 4 * ∫ ω, (∑ j, X ω j ^ 2) ^ 2 ∂μ := fun i => by
    have hl := lintegral_four_of_indep (hG i) hX (hind i) c
    have hfin : ∫⁻ ω, ENNReal.ofReal (Y i ω ^ 4) ∂μ ≠ ⊤ := by
      rw [hl, ← ofReal_integral_eq_lintegral_ofReal hR (Filter.Eventually.of_forall fun ω => by positivity)]
      exact ENNReal.ofReal_ne_top
    have hint : Integrable (fun ω => Y i ω ^ 4) μ :=
      (integrable_toReal_of_lintegral_ne_top ((hYm i).pow_const 4).ennreal_ofReal hfin).congr
        (Filter.Eventually.of_forall fun ω => ENNReal.toReal_ofReal (by positivity))
    refine ⟨hint, ?_⟩
    rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall fun ω => by positivity)
      hint.aestronglyMeasurable, hl, ← ofReal_integral_eq_lintegral_ofReal hR
      (Filter.Eventually.of_forall fun ω => by positivity), ENNReal.toReal_ofReal
      (integral_nonneg fun ω => by positivity), ← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by simp only; ring)
  have hm0 : (m : ℝ) ≠ 0 := by positivity
  have hB : Integrable (fun ω => (∑ i, Y i ω ^ 4) / m) μ :=
    (integrable_finsetSum _ fun i _ => (hY4 i).1).div_const _
  have hle : ∀ ω, ((∑ i, Y i ω ^ 2) / m) ^ 2 ≤ (∑ i, Y i ω ^ 4) / m := fun ω => by
    have h := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun i => Y i ω ^ 2)
    simp only [Finset.card_univ, Fintype.card_fin, ← pow_mul] at h
    rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [h, (by positivity : (0 : ℝ) < m)]
  have hms : AEMeasurable (fun ω => (∑ i, Y i ω ^ 2) / m) μ :=
    (Finset.aemeasurable_fun_sum _ fun i _ => (hYm i).pow_const 2).div_const _
  have hint : Integrable (fun ω => ((∑ i, Y i ω ^ 2) / m) ^ 2) μ :=
    hB.mono' (hms.pow_const 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        exact hle ω)
  refine ⟨hint, (integral_mono hint hB hle).trans_eq ?_⟩
  rw [integral_div, integral_finsetSum _ fun i _ => (hY4 i).1]
  simp only [fun i => (hY4 i).2, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- The squared norm of the first `d` entries is `d` times their mean square. -/
theorem sum_sq_eq_ms (d : ℕ) (x : ℕ → ℝ) : ∑ j : Fin d, x j ^ 2 = d * ms d x := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp
  · rw [ms, Finset.sum_range, mul_div_cancel₀ _ (by positivity)]

/-- A vector measurable entrywise for any σ-algebra `m`. -/
theorem measurable_vec {α : Type*} {m : MeasurableSpace α} {n : ℕ} {f : α → Fin n → ℝ}
    (h : ∀ l, Measurable[m] fun a => f a l) : Measurable[m] f :=
  measurable_pi_iff.mpr h

/-- A function of source `p` and one of the sources `D ∌ p` are independent. -/
theorem indepFun_of_sources {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} (hS : Sources S μ) {N : ℝ}
    {p : String} {D : List String} (hp : p ∉ D) {β γ : Type*} [MeasurableSpace β] [MeasurableSpace γ] {f : Ω → β}
    {g : Ω → γ} (hf : Measurable[S p N] f) (hg : Measurable[⨆ l ∈ D, S l N] g) : IndepFun f g μ := by
  rw [IndepFun_iff_Indep]
  exact indep_of_indep_of_le (hS.indep_one N (D := {l | l ∈ D}) hp) hf.comap_le hg.comap_le

/-- Scaled rows of a standard Gaussian vector: in L², pairwise orthogonal, second moment `c²`. -/
theorem scaled_gaussian_row {μ : Measure Ω} [IsProbabilityMeasure μ] {n : ℕ} {G : Ω → Fin n → ℝ}
    (hG : HasLaw G (Measure.pi fun _ => gaussianReal 0 1) μ) (c : ℝ) :
    (∀ l, MemLp (fun ω => c * G ω l) 2 μ) ∧ (∀ l l', l ≠ l' → ∫ ω, c * G ω l * (c * G ω l') ∂μ = 0) ∧
      ∀ l, ∫ ω, (c * G ω l) ^ 2 ∂μ = c ^ 2 := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  have : IsProbabilityMeasure (volume : Measure Ω) := (inferInstance : IsProbabilityMeasure μ)
  have hlaw : ∀ l, HasLaw (fun ω => G ω l) (gaussianReal 0 1) μ := fun l =>
    (measurePreserving_eval (fun _ => gaussianReal 0 1) l).hasLaw.comp hG
  have hrow : iIndepFun (fun l ω => G ω l) μ := (iIndepFun_iff_hasLaw_pi_pi hlaw).mpr hG
  obtain ⟨hL2, hmean, hvar, -⟩ := gaussian_row_hypotheses (n := n) 1 0 (fun l ω => G ω l) 0 hlaw hrow
  have horth := uncorrelated_of_iIndepFun _ hL2 hrow hmean
  refine ⟨fun l => (hL2 l).const_mul _, fun l l' h => ?_, fun l => ?_⟩
  · simp only [mul_mul_mul_comm, integral_const_mul]
    rw [show (∫ ω, G ω l * G ω l' ∂μ) = 0 from horth l l' h, mul_zero]
  · simp only [mul_pow, integral_const_mul]
    rw [show (∫ ω, G ω l ^ 2 ∂μ) = 1 from (hvar l).trans NNReal.coe_one, mul_one]

/-- Rows from source `p ∉ D` against an input of the sources `D` with an integrable mean square are fresh
    (`FreshRows`): the input's entries in L², each row independent of the input (`Sources`). -/
theorem freshRows_of_srcRows {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} (hS : Sources S μ) {p : String}
    {D : List String} (hp : p ∉ D) {d m : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {W : ℝ → Ω → ℕ → ℕ → ℝ} {s : ℝ → ℝ} {N : ℝ}
    (hW : SrcRows S μ p d m W s N) (hv : Measurable[⨆ l ∈ D, S l N] fun ω (l : Fin (d N)) => v N ω l)
    (hms : Integrable (fun ω => ms (d N) (v N ω)) μ) : FreshRows μ d m v W s N := by
  have hva : Measurable fun ω (l : Fin (d N)) => v N ω l := hv.mono (iSup₂_le fun l _ => (hS N).1 l) le_rfl
  refine ⟨fun l => memLp_of_ms hms l.2 ((measurable_pi_apply l).comp hva).aestronglyMeasurable, fun i => ?_⟩
  obtain ⟨hmeas, h1, h2, h3⟩ := hW i i.2
  exact ⟨h1, h2, h3, indepFun_of_sources hS hp hmeas hv⟩

/-- Gaussian rows `G` from source `p`, scaled by `s`, are rows of second moment `s²` from `p`. -/
theorem srcRows_of_gaussRows {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
    {p : String} {d m : ℝ → ℕ} {G : ℝ → Ω → ℕ → ℕ → ℝ} {s : ℝ → ℝ} {N : ℝ} (hG : GaussRows S μ p d m G N) :
    SrcRows S μ p d m (fun N ω i l => s N * G N ω i l) s N := fun i hi =>
  let h := scaled_gaussian_row (hG i hi).1 (s N)
  ⟨(by fun_prop : Measurable fun (y : Fin (d N) → ℝ) (l : Fin (d N)) => s N * y l).comp (hG i hi).2, h.1, h.2.1,
    h.2.2⟩

omit [MeasurableSpace Ω] in
/-- An output entry of `linearExec` with weights `s G`. -/
theorem linearExec_gauss_apply {m d : ℝ → ℕ} {kf s : ℝ → ℝ} {G : ℝ → Ω → ℕ → ℕ → ℝ} {N : ℝ} {ω : Ω}
    {x : ℕ → ℝ} {i : ℕ} (hi : i < m N) :
    linearExec m d kf (fun N ω i l => s N * G N ω i l) N ω [x] i
      = ∑ j : Fin (d N), kf N * s N * G N ω i j * x j := by
  simp only [linearExec, hi, dite_true, List.headD_cons, Ops.linear_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

omit [MeasurableSpace Ω] in
/-- The executed linear op's output is measurable where its rows and its input are (any σ-algebra). -/
theorem measurable_linearExec {mΩ : MeasurableSpace Ω} {od d : ℝ → ℕ} {kf : ℝ → ℝ} {W : ℝ → Ω → ℕ → ℕ → ℝ}
    {x : ℝ → Ω → ℕ → ℝ} {N : ℝ} (hW : ∀ i < od N, Measurable[mΩ] fun ω (l : Fin (d N)) => W N ω i l)
    (hx : Measurable[mΩ] fun ω (l : Fin (d N)) => x N ω l) :
    Measurable[mΩ] fun ω (i : Fin (od N)) => linearExec od d kf W N ω [x N ω] i := by
  refine measurable_pi_iff.mpr fun i => ?_
  simp only [linearExec, i.2, dite_true, List.headD_cons, Ops.linear_apply]
  exact (Finset.measurable_sum _ fun j _ =>
    ((measurable_pi_apply j).comp (hW i i.2)).mul ((measurable_pi_apply j).comp hx)).mul_const _

/-- **A linear-forward op at init is locally sound** under `Pre.freshGaussianLinear C gauss`: on an input within a
    certificate of exponent `x`, the executed `Ops.linear` is within the certificate of the engine's generated forward
    rule (exponent σ + fan_in/2 + x + factor) with the constants `linearκ C`: upper `b sHi kHi hi`, lower
    `a sLo kLo lo` when the input's is declared, threshold `max N0 C.N0`; its law facts `linearLaw C gauss` (a fresh
    Gaussian row against its independent input gives a Gaussian mixture), and its sources the weight's and the
    input's. -/
theorem linearForward_init_kindSound {kind : String}
    (hkind : ∃ rs, Gen.forwardRules kind = some rs ∧ rs.forward = Gen.linearForward) (hdraw : drawOf kind = some .param)
    (C : LinearConsts) (gauss : Bool) : KindSound kind (freshGaussianLinear (Ω := Ω) C gauss) := by
  intro A r _ asm S n μ ins od hk hpre cs c hcs hc
  obtain ⟨d, v, σ, k, mu, g, kf, s, W, p, hd, hv, hp, hpn, hng, hf, hcoh, hexec, hκ, hlaw, hS, hμ, ha, hsLo,
    hkLo, hrows, hb⟩ := hpre
  have := hμ
  have hsrc : n.op.src = some [p] := by simp [FOp.src, hk ▸ hdraw, hp, hpn]
  have hsr : ∀ N : ℝ, 1 ≤ N → SrcRows S μ p d od W s N := by
    cases gauss with
    | false => exact hrows
    | true =>
      obtain ⟨G, rfl, hG⟩ := hrows
      exact fun N hN => srcRows_of_gaussRows (hG N hN)
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he, hfresh, rfl⟩ := certify_one hd hv hcs hc
  rw [hp] at hng he
  have hval := linear_init_rule_val (A := A) (r := r) (hk ▸ hkind) hng hf hcoh he
  obtain ⟨D, hD, hpD⟩ : ∃ D, cx.deps = some D ∧ p ∉ D := by
    cases hD : cx.deps with
    | none => simp [Node.fresh, FOp.fresh, hsrc, hD] at hfresh
    | some D => exact ⟨D, rfl, by simpa [Node.fresh, FOp.fresh, hsrc, hD] using hfresh⟩
  simp only [hv, hexec, List.map_cons, List.map_nil]
  set vf := val A r (fans n.op.op).1
  set ξ := val A r cx.exp
  have hasm0 : (∀ t ∈ (Cert.of e (n.κ [cx]) (n.stated ++ cx.stated).eraseDups (n.law [cx]) (n.deps [cx])).stated,
      asm t) → ∀ t ∈ cx.stated, asm t := fun hasm t ht => hasm t (stated_sub (List.Subset.refl _) t ht)
  -- the gain and the scale at `N`
  have hgain : ∀ N : ℝ, 1 ≤ N → C.N0 ≤ N → 0 < od N ∧ 0 < d N ∧
      0 ≤ kf N ^ 2 * s N ^ 2 * d N ∧
      kf N ^ 2 * s N ^ 2 * d N ≤ C.b * C.sHi * C.kHi * (N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)) ∧
      C.a * C.sLo * C.kLo * (N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)) ≤ kf N ^ 2 * s N ^ 2 * d N ∧
      N ^ (2 * val A r e) = N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k) * N ^ (2 * ξ) := fun N hN hN0 => by
    have hN' : 0 < N := by linarith
    have hbN := hb N hN hN0
    obtain ⟨hn, hup, hlo⟩ := linear_gain_bounds ha hsLo (by positivity) (by positivity) hbN
    refine ⟨hbN.1, hn, by positivity, hup, hlo, ?_⟩
    rw [hval, ← Real.rpow_add hN', ← Real.rpow_add hN', ← Real.rpow_add hN']
    ring_nf
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  all_goals
    obtain ⟨hxint, hxhold⟩ := hcx (hasm0 hasm)
    obtain ⟨hxlaw, hxdeps, hxm⟩ := hfx (hasm0 hasm)
    rw [hD] at hxdeps
    have hfr : ∀ N : ℝ, 1 ≤ N → FreshRows μ d od v W s N := fun N hN =>
      freshRows_of_srcRows hS hpD (hsr N hN) (hxdeps N hN) (hxint N hN)
  · refine ⟨fun N hN => (linear_ems (hfr N hN)).1, ?_⟩
    simp only [Holds, Cert.of, hκ, linearκ]
    refine Within.mul hxhold (fun N => kf N ^ 2 * s N ^ 2 * d N)
      (fun N => N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)) (le_max_left _ _) rfl lo_map
      (fun _ => by positivity) fun N hN hN0 => ?_
    obtain ⟨hm, hn, h0, hup, hlo, hsc⟩ := hgain N hN ((le_max_right _ _).trans hN0)
    refine ⟨by rw [(linear_ems (kf := kf) (hfr N hN)).2 hm hn]; ring, by rw [hsc], ems_nonneg μ d v N,
      by positivity, h0, hup, fun _ => hlo⟩
  -- the sources and measurability, then the law facts
  refine ⟨?_, ?_, fun N hN => measurable_linearExec (fun i hi => (hsr N hN i hi).1.mono ((hS N).1 p) le_rfl)
    (hxm N hN)⟩
  swap
  · simp only [Cert.of]
    rw [Node.deps_one hsrc hD]
    intro N hN
    exact measurable_linearExec (fun i hi => (hsr N hN i hi).1.mono
      (le_iSup₂ (f := fun l (_ : l ∈ ([p] ++ D).eraseDups) => S l N) p (by simp)) le_rfl)
      (measurable_deps_mono (fun l hl => by simp [hl]) (hxdeps N hN))
  cases gauss with
  | false =>
    simp only [Cert.of, hlaw, linearLaw, Bool.false_eq_true, ↓reduceIte]
    exact lawHolds_unknown _ _ _ _ _
  | true =>
  obtain ⟨G, rfl, hrows⟩ := hrows
  have hx4 := q4e_sound hxint hxhold hxm hxlaw
  simp only [LawHolds, Cert.of, hlaw, linearLaw, ↓reduceIte, hκ, linearκ]
  -- shared per-`N` data: the input vector, the rows, their independence
  have hXa : ∀ N : ℝ, 1 ≤ N → Measurable fun ω (l : Fin (d N)) => v N ω l := hxm
  have hind : ∀ N : ℝ, 1 ≤ N → ∀ i : Fin (od N), IndepFun (fun ω (l : Fin (d N)) => G N ω i l)
      (fun ω (l : Fin (d N)) => v N ω l) μ := fun N hN i =>
    indepFun_of_sources hS hpD (hrows N hN i i.2).2 (hxdeps N hN)
  have hQ0 : ∀ Q, cx.q4e = some Q → ∀ N : ℝ, 1 ≤ N → max cx.N0 C.N0 ≤ N → 0 ≤ Q * N ^ (4 * ξ) := fun Q hQ N hN hN0 =>
    (integral_nonneg fun _ => sq_nonneg _).trans ((hx4.1 Q hQ N hN ((le_max_left _ _).trans hN0)).2)
  have hsq : ∀ {N : ℝ} (x : ℝ), 0 < N → N ^ (4 * x) = (N ^ (2 * x)) ^ 2 := fun x hN => by
    rw [show 4 * x = 2 * x * 2 by ring, Real.rpow_mul hN.le, Real.rpow_two]
  refine ⟨fun Q' hQ' N hN hN0 => ?_, fun T hT N hN hN0 => ?_⟩
  · obtain ⟨Q, hQ, rfl⟩ := Option.map_eq_some_iff.mp hQ'
    obtain ⟨hm, -, h0, hup, -, hsc⟩ := hgain N hN ((le_max_right _ _).trans hN0)
    obtain ⟨hq4i, hq4⟩ := hx4.1 Q hQ N hN ((le_max_left _ _).trans hN0)
    have hX4 : Integrable (fun ω => (∑ j : Fin (d N), v N ω j ^ 2) ^ 2) μ :=
      (hq4i.const_mul ((d N : ℝ) ^ 2)).congr (Filter.Eventually.of_forall fun ω => by
        simp only [sum_sq_eq_ms]
        ring)
    obtain ⟨hyi, hy⟩ := linear_q4_at hm (fun i => (hrows N hN i i.2).1) (hXa N hN).aemeasurable (hind N hN)
      (kf N * s N) hX4
    have hms : ∀ ω, ms (od N) (linearExec od d kf (fun N ω i l => s N * G N ω i l) N ω [v N ω]) =
        (∑ i : Fin (od N), (∑ j : Fin (d N), kf N * s N * G N ω i j * v N ω j) ^ 2) / od N := fun ω => by
      rw [ms, Finset.sum_range]
      simp only [linearExec_gauss_apply (Fin.is_lt _)]
    simp only [hms]
    refine ⟨hyi, hy.trans ?_⟩
    have hE : ∫ ω, (∑ j : Fin (d N), v N ω j ^ 2) ^ 2 ∂μ = (d N : ℝ) ^ 2 * ∫ ω, ms (d N) (v N ω) ^ 2 ∂μ := by
      rw [← integral_const_mul]
      exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by simp only [sum_sq_eq_ms]; ring)
    set Z := N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)
    have hQP := hQ0 Q hQ N hN hN0
    have hg2 : (kf N ^ 2 * s N ^ 2 * d N) ^ 2 ≤ (C.b * C.sHi * C.kHi * Z) ^ 2 := pow_le_pow_left₀ h0 hup 2
    have hN' : 0 < N := by linarith
    rw [hsq ξ hN'] at hQP hq4
    rw [hE, hsq _ hN', hsc]
    calc 3 * (kf N * s N) ^ 4 * ((d N : ℝ) ^ 2 * ∫ ω, ms (d N) (v N ω) ^ 2 ∂μ)
        = 3 * (kf N ^ 2 * s N ^ 2 * d N) ^ 2 * ∫ ω, ms (d N) (v N ω) ^ 2 ∂μ := by ring
      _ ≤ 3 * (kf N ^ 2 * s N ^ 2 * d N) ^ 2 * (Q * (N ^ (2 * ξ)) ^ 2) := by gcongr
      _ ≤ 3 * (C.b * C.sHi * C.kHi * Z) ^ 2 * (Q * (N ^ (2 * ξ)) ^ 2) := by gcongr
      _ = _ := by ring
  · obtain ⟨Q, hQ, hT⟩ := Option.bind_eq_some_iff.mp hT
    obtain ⟨l, hl, rfl⟩ := Option.map_eq_some_iff.mp hT
    obtain ⟨-, -, h0, hup, -, hsc⟩ := hgain N hN ((le_max_right _ _).trans hN0)
    have hNx := (le_max_left _ _).trans hN0
    obtain ⟨hq4i, hq4⟩ := hx4.1 Q hQ N hN hNx
    have hN' : 0 < N := by linarith
    have hQP := hQ0 Q hQ N hN hN0
    rw [hsq ξ hN'] at hQP hq4
    have hl0 : 0 < l := hxhold.1 l hl
    have hE1 : l * N ^ (2 * ξ) ≤ ems μ d v N := ((hxhold.2 N hN hNx).2 l hl)
    set Z := N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r k)
    set g := kf N ^ 2 * s N ^ 2 * d N
    set f : Ω → ℝ := fun ω => (kf N * s N) ^ 2 * ∑ j : Fin (d N), v N ω j ^ 2
    have hf : ∀ ω, f ω = g * ms (d N) (v N ω) := fun ω => by simp only [f, g, sum_sq_eq_ms]; ring
    have h1 : Integrable f μ :=
      ((hxint N hN).const_mul g).congr (Filter.Eventually.of_forall fun ω => (hf ω).symm)
    have h2 : Integrable (fun ω => f ω ^ 2) μ :=
      (hq4i.const_mul (g ^ 2)).congr (Filter.Eventually.of_forall fun ω => by simp only [hf]; ring)
    obtain ⟨hm1, hm2⟩ := mixLaw_moments (fun ω => by positivity) h1 h2
    refine ⟨fun _ => μ.map fun ω => (f ω).toNNReal, fun i hi => ⟨(hasLaw_gaussMix_of_indep (hrows N hN i hi).1
      (hXa N hN).aemeasurable (hind N hN ⟨i, hi⟩) (kf N * s N)).congr
        (Filter.Eventually.of_forall fun ω => linearExec_gauss_apply hi), ?_, ?_⟩⟩
    · rw [hm1]
      exact ENNReal.ofReal_ne_top
    have hI1 : ∫ ω, f ω ∂μ = g * ems μ d v N := by
      simp only [hf, ems]
      exact integral_const_mul _ _
    have hI2 : ∫ ω, f ω ^ 2 ∂μ = g ^ 2 * ∫ ω, ms (d N) (v N ω) ^ 2 ∂μ := by
      simp only [hf, mul_pow]
      exact integral_const_mul _ _
    have hP : 0 < N ^ (2 * ξ) := Real.rpow_pos_of_pos hN' _
    have hZ : 0 < Z := by positivity
    have hQ' : 0 ≤ Q := by nlinarith [pow_pos hP 2]
    have hB : 0 ≤ C.b * C.sHi * C.kHi := by nlinarith
    unfold MixRatio
    rw [hm1, hm2, ← ENNReal.ofReal_mul' (integral_nonneg fun ω => by positivity), hI1, hI2, hsc]
    refine ENNReal.ofReal_le_ofReal ?_
    calc g ^ 2 * ∫ ω, ms (d N) (v N ω) ^ 2 ∂μ ≤ g ^ 2 * (Q * (N ^ (2 * ξ)) ^ 2) := by gcongr
      _ ≤ g * (C.b * C.sHi * C.kHi * Z) * (Q * (N ^ (2 * ξ)) ^ 2) := by
        rw [sq g]
        gcongr
      _ = C.b * C.sHi * C.kHi * Q / l * (Z * N ^ (2 * ξ)) * (g * (l * N ^ (2 * ξ))) := by
        field_simp
      _ ≤ _ := by gcongr

/-- **A linear op at init is locally sound** under `Pre.freshGaussianLinear C gauss`
    (`linearForward_init_kindSound`). -/
theorem linear_init_kindSound (C : LinearConsts) (gauss : Bool) :
    KindSound "linear" (freshGaussianLinear (Ω := Ω) C gauss) :=
  linearForward_init_kindSound ⟨_, rfl, rfl⟩ rfl C gauss

/-- **A grouped op at init is locally sound** under `Pre.freshGaussianLinear C gauss`: its forward rule is
    linear's. -/
theorem grouped_init_kindSound (C : LinearConsts) (gauss : Bool) :
    KindSound "grouped" (freshGaussianLinear (Ω := Ω) C gauss) :=
  linearForward_init_kindSound ⟨_, rfl, rfl⟩ rfl C gauss

/-! ### Non-vacuity: Gaussian weights on a growing ray -/

/-- iid N(0, 1) entries `ω (i, j)`. -/
noncomputable def gaussianEntries : Measure (ℕ × ℕ → ℝ) := Measure.infinitePi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure gaussianEntries := by unfold gaussianEntries; infer_instance

theorem coord_hasLaw (q : ℕ × ℕ) : HasLaw (fun ω : ℕ × ℕ → ℝ => ω q) (gaussianReal 0 1) gaussianEntries :=
  ⟨(measurable_pi_apply q).aemeasurable, Measure.infinitePi_map_eval _ q⟩

theorem coord_iIndep : iIndepFun (fun q (ω : ℕ × ℕ → ℝ) => ω q) gaussianEntries :=
  iIndepFun_infinitePi (P := fun _ => gaussianReal 0 1) (X := fun _ => id) fun _ => measurable_id

/-- Scaled iid standard Gaussians `c ω (g l)` at distinct coordinates: in L², pairwise orthogonal, second moment
    `c²`. -/
theorem gaussian_scaled_row {n : ℕ} (g : Fin n → ℕ × ℕ) (hg : Function.Injective g) (c : ℝ) :
    (∀ l, MemLp (fun ω : ℕ × ℕ → ℝ => c * ω (g l)) 2 gaussianEntries) ∧
      (∀ l l', l ≠ l' → ∫ ω, c * ω (g l) * (c * ω (g l')) ∂gaussianEntries = 0) ∧
      ∀ l, ∫ ω, (c * ω (g l)) ^ 2 ∂gaussianEntries = c ^ 2 :=
  scaled_gaussian_row ((coord_iIndep.precomp hg).hasLaw_pi fun l => coord_hasLaw (g l)) c

/-- Rows of scaled iid Gaussians `c N ω (g N i l)`, distinct coordinates within a row, against the all-ones input:
    fresh at `N` with second moment `c²`. -/
theorem gaussian_freshRows {d m : ℝ → ℕ} (c : ℝ → ℝ) (g : ℝ → ℕ → ℕ → ℕ × ℕ) {N : ℝ}
    (hg : ∀ i, Function.Injective fun l : Fin (d N) => g N i l) :
    FreshRows gaussianEntries d m (fun _ _ _ => 1) (fun N ω i l => c N * ω (g N i l)) c N :=
  ⟨fun _ => memLp_const 1, fun i =>
    let h := gaussian_scaled_row (fun l : Fin (d N) => g N i l) (hg i) (c N)
    ⟨h.1, h.2.1, h.2.2, indepFun_const_right _ _⟩⟩

/-- The σ-algebra of the coordinates `B` of a draw `ω : ι → ℝ`. -/
@[instance_reducible]
def coordSigma {ι : Type*} (B : Set ι) : MeasurableSpace (ι → ℝ) :=
  ⨆ q ∈ B, MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance

theorem measurable_coordSigma {ι : Type*} {B : Set ι} {q : ι} (hq : q ∈ B) :
    Measurable[coordSigma B] fun ω : ι → ℝ => ω q :=
  (comap_measurable _).mono
    (le_iSup₂ (f := fun q (_ : q ∈ B) => MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance) q hq) le_rfl

/-- **Disjoint coordinate blocks of independent coordinates are a source model**: source `l` at `N` draws the
    coordinates `B l N`. -/
theorem sources_of_blocks {ι : Type*} {μ : Measure (ι → ℝ)} (hind : iIndepFun (fun q (ω : ι → ℝ) => ω q) μ)
    (B : String → ℝ → Set ι) (hB : ∀ N l l', l ≠ l' → Disjoint (B l N) (B l' N)) :
    Sources (fun l N => coordSigma (B l N)) μ := by
  have hle : ∀ q, MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance ≤
      (inferInstance : MeasurableSpace (ι → ℝ)) :=
    fun q => (measurable_pi_apply q).comap_le
  have hI := (iIndepFun_iff_iIndep _ _ μ).mp hind
  refine fun N => ⟨fun l => iSup₂_le fun q _ => hle q, fun D D' hD => ?_⟩
  have hsub : ∀ D : Set String, ⨆ l ∈ D, coordSigma (B l N) ≤
      ⨆ q ∈ ⋃ l ∈ D, B l N, MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance :=
    fun D => iSup₂_le fun l hl => iSup₂_le fun q hq => le_iSup₂ (f := fun q (_ : q ∈ ⋃ l ∈ D, B l N) =>
      MeasurableSpace.comap (fun ω : ι → ℝ => ω q) inferInstance) q (Set.mem_biUnion hl hq)
  refine indep_of_indep_of_le (indep_iSup_of_disjoint hle hI ?_) (hsub D) (hsub D')
  rw [Set.disjoint_left]
  intro q hq hq'
  obtain ⟨l, hl, hql⟩ := Set.mem_iUnion₂.mp hq
  obtain ⟨l', hl', hql'⟩ := Set.mem_iUnion₂.mp hq'
  exact Set.disjoint_left.mp (hB N l l' fun h => Set.disjoint_left.mp hD hl (h ▸ hl')) hql hql'

/-- Rows `ω (g N i l)` at distinct coordinates of source `p`'s block are Gaussian rows from `p`. -/
theorem gaussRows_coords {B : String → ℝ → Set (ℕ × ℕ)} {p : String} {d m : ℝ → ℕ} (g : ℝ → ℕ → ℕ → ℕ × ℕ)
    {N : ℝ} (hg : ∀ i, Function.Injective fun l : Fin (d N) => g N i l)
    (hgB : ∀ i < m N, ∀ l < d N, g N i l ∈ B p N) :
    GaussRows (fun l N => coordSigma (B l N)) gaussianEntries p d m (fun N ω i l => ω (g N i l)) N := fun i hi =>
  ⟨(coord_iIndep.precomp (hg i)).hasLaw_pi fun _ => coord_hasLaw _,
    measurable_vec fun l => measurable_coordSigma (hgB i hi l l.2)⟩

/-- The witness's constants: fan-in within `[1, 2] N`, `s²` and `k²` exact, from `N = 1`. -/
def witnessConsts : LinearConsts := ⟨1, 2, 1, 1, 1, 1, 1⟩

/-- `Mlp2`'s hidden linear op `W_h1` (σ = width^(-1/2), fan-in width, factor 1) reading tensor 0, executed with the
    `⌈N⌉ × ⌈N⌉` weights `N^(-1/2) ω (i, j)`, its own draw `W_h1`. -/
noncomputable def witnessNode : Node (ℕ × ℕ → ℝ) where
  op := (Mlp2.linear "W_h1" 0 (Mlp2.width 1) (Mlp2.width 1) (Mlp2.width (-1/2)) (Mlp2.width (-1)) Exp.one).toFOp
  exec := linearExec (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun _ => 1) fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j)
  κ := linearκ witnessConsts
  law := linearLaw witnessConsts true

theorem witnessNode_src : witnessNode.op.src = some ["W_h1"] := rfl

/-- The all-ones input's certificate: exponent 1, exact, fourth moment 1, deterministic. -/
def onesCert : Cert := ⟨Exp.one, 1, some 1, 1, [], { q4 := some 1 }, some []⟩

/-- The witness ray: width grows as `N`. -/
abbrev wA : Finset String := {"width"}

theorem val_wwidth (q : ℚ) : val wA (fun _ => 1) (Mlp2.width q) = q := by
  simp [val, Mlp2.width, Exp.get]

/-- **`freshGaussianLinear` is satisfiable on a growing ray**, for any op of parameter `p`, σ = width^(-1/2), fan-in
    width, factor 1, no pretrained part and no weight reuse, executed on width `⌈N⌉` with iid Gaussian weights of
    variance `N^(-1)` drawn from its source `p`'s coordinates (pairwise-disjoint blocks `B`), on any input `x`. -/
theorem freshGaussianLinear_gaussian (asm : String → Prop) {n : Node (ℕ × ℕ → ℝ)} {mu g : Option Exp} {p : String}
    {B : String → ℝ → Set (ℕ × ℕ)} (hB : ∀ N l l', l ≠ l' → Disjoint (B l N) (B l' N))
    (hBp : ∀ N : ℝ, ∀ i j, i < ⌈N⌉₊ → j < ⌈N⌉₊ → (i, j) ∈ B p N)
    (hp : n.op.p = some ⟨some (Mlp2.width (-1/2)), mu, g⟩) (hng : pretrainedShape n.op.p = false)
    (hf : n.op.ctx.factor = some Exp.one) (hcoh : initCoherent n.op.op n.op.ctx.assumptions = false)
    (hfan : (fans n.op.op).1 = Mlp2.width 1) (hexec : n.exec = witnessNode.exec) (hκ : n.κ = linearκ witnessConsts)
    (hlaw : n.law = linearLaw witnessConsts true) (hpn : n.op.op.paramName = some p)
    (x : ℝ → (ℕ × ℕ → ℝ) → ℕ → ℝ) :
    freshGaussianLinear witnessConsts true wA (fun _ => 1) asm (fun l N => coordSigma (B l N)) n gaussianEntries
      ⟨[fun N => ⌈N⌉₊], [x]⟩ (fun N => ⌈N⌉₊) := by
  refine ⟨_, _, _, _, _, _, fun _ => 1, fun N => N ^ (-1/2 : ℝ), fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), p, rfl,
    rfl, hp, hpn, hng, hf, hcoh, hexec, hκ, hlaw, sources_of_blocks coord_iIndep B hB, inferInstance, one_pos,
    one_pos, one_pos, ⟨fun N ω i j => ω (i, j), rfl, fun N _ => gaussRows_coords (fun _ i l => (i, l))
      (fun i l l' h => Fin.ext (by simpa using h)) fun i hi l hl => hBp N i l hi hl⟩, fun N hN hN0 => ?_⟩
  have hN' : 0 < N := by linarith
  simp only [hfan, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul, one_pow,
    le_refl, and_true, witnessConsts]
  refine ⟨Nat.ceil_pos.mpr (by linarith), Nat.le_ceil N, ?_, ?_⟩
  · linarith [Nat.ceil_lt_add_one hN'.le]
  · rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
    norm_num

/-- The all-ones input lies within `onesCert` (any sources: it is a function of none). -/
theorem onesCert_conc (asm : String → Prop) (S : String → ℝ → MeasurableSpace (ℕ × ℕ → ℝ)) :
    ConcF wA (fun _ => 1) asm S gaussianEntries (fun N => ⌈N⌉₊) (fun _ _ _ => 1) onesCert := by
  have hms1 : ∀ N : ℝ, 1 ≤ N → ms ⌈N⌉₊ (fun _ => (1 : ℝ)) = 1 := fun N hN => by
    have : (⌈N⌉₊ : ℝ) ≠ 0 := by have := Nat.ceil_pos.mpr (by linarith : 0 < N); positivity
    simp [ms, this]
  refine ⟨fun _ => ⟨fun N hN => ?_, fun l hl => ?_, fun N hN _ => ?_⟩, fun _ => ⟨⟨fun Q hQ N hN _ => ?_, ?_⟩,
    fun _ _ => measurable_const, fun _ _ => measurable_const⟩⟩
  · exact (integrable_const 1).congr (Filter.Eventually.of_forall fun _ => (hms1 N hN).symm)
  · simp only [onesCert, Option.some.injEq] at hl
    simp [← hl]
  · simp [ems, hms1 N hN, onesCert]
  · simp only [onesCert, Option.some.injEq] at hQ
    subst hQ
    simp only [hms1 N hN, one_pow, onesCert, val_one, mul_zero, Real.rpow_zero, mul_one]
    exact ⟨integrable_const 1, by simp⟩
  · intro T hT
    simp [onesCert] at hT

/-- The witnesses' source blocks: `W_h1` draws the rows below `⌈N⌉`, `W_h2` the next `⌈N⌉`, `input` (a random graph
    input) the rest; no other source draws. -/
def witnessBlocks (l : String) (N : ℝ) : Set (ℕ × ℕ) :=
  if l = "W_h1" then {q | q.1 < ⌈N⌉₊} else if l = "W_h2" then {q | ⌈N⌉₊ ≤ q.1 ∧ q.1 < 2 * ⌈N⌉₊}
  else if l = "input" then {q | 2 * ⌈N⌉₊ ≤ q.1} else ∅

theorem witnessBlocks_disjoint (N : ℝ) (l l' : String) (h : l ≠ l') :
    Disjoint (witnessBlocks l N) (witnessBlocks l' N) := by
  unfold witnessBlocks
  rw [Set.disjoint_left]
  intro q hq hq'
  split_ifs at hq hq' <;> subst_vars
  all_goals first | exact h rfl | exact hq | exact hq' | (simp only [Set.mem_ofPred_eq] at hq hq'; omega)

/-- The witnesses' source model: each source draws its block's coordinates (`sources_of_blocks`). -/
@[instance_reducible]
def witnessSrc (l : String) (N : ℝ) : MeasurableSpace (ℕ × ℕ → ℝ) := coordSigma (witnessBlocks l N)

theorem witnessSrc_sources : Sources witnessSrc gaussianEntries :=
  sources_of_blocks coord_iIndep witnessBlocks witnessBlocks_disjoint

/-- **`freshGaussianLinear` is satisfiable on a growing ray**: on width `⌈N⌉` with iid Gaussian weights of variance
    `N^(-1)` drawn from `W_h1`'s block, the engine's `W_h1` op and an all-ones input (within `onesCert`), the
    precondition holds and the rule certifies the output. -/
theorem freshGaussianLinear_witness (asm : String → Prop) :
    freshGaussianLinear witnessConsts true wA (fun _ => 1) asm witnessSrc witnessNode gaussianEntries
        ⟨[fun N => ⌈N⌉₊], [fun _ _ _ => 1]⟩ (fun N => ⌈N⌉₊) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊) (fun _ _ _ => 1) onesCert ∧
      ∃ c, witnessNode.certify [onesCert] = some c := by
  refine ⟨freshGaussianLinear_gaussian (n := witnessNode) asm witnessBlocks_disjoint
    (fun N i j hi _ => by simp [witnessBlocks, hi]) rfl rfl rfl rfl rfl rfl rfl rfl rfl _, onesCert_conc asm _, ?_⟩
  have : ((forwardNode witnessNode.op.op witnessNode.op.inputs witnessNode.op.p witnessNode.op.ctx).rule
      [Exp.one]).isSome = true := by decide +kernel
  exact Option.isSome_iff_exists.mp (by
    simpa [Node.certify, Node.rule, Node.fresh, FOp.fresh, witnessNode_src, onesCert] using this)

end TensorEngine.AbsInt
