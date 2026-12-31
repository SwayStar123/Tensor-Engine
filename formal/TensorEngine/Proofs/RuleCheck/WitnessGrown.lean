/- Non-vacuity witness for the grown-part term of the model's `forward` (`FwdHyp.grown`, `forwardNode_localSound`): a
   PRETRAINED head on a GROWING ray (fan-in ⌈N⌉ + 1, one output), whose weight is a random part plus a nonzero grown part.

   The head: init rows Rademacher with entries N^-1 (the scale the engine derives for a head: a fresh frozen head with
   this init has logits of size N^(-1/2)), plus a grown part with every entry N^-1 (the accumulated update of a
   pretraining run), on the constant input 1. Its logits are y = (W0 + G) 1: E y² = (n/N)² + n/N² ∈ [1, 10] along the
   ray, Θ(1), while the random part alone has E (W0 1)² = n/N² ≤ 3/N: the grown part is what the model's extra term
   accounts for, and it dominates. The theorems below show, for the executed network (not the engine's decomposition):
   * `headFwdHyp`: every hypothesis of `FwdHyp.grown` holds (the random part's init claim for its Rademacher rows, the
     grown action's bound for the delta rule `grownDelta_linear`, the output at most twice the sum of the two parts);
   * `head_forward_exponent`: the model's `forward` computes the exponent 0 (`Exp.one`) for it, from the two terms
     N^(-1/2) (the random part) and N^0 (the grown part);
   * `head_logits_upper`: by `forwardNode_localSound`, E y² ≤ C along the ray; `head_logits_lower`: E y² ≥ 1, so the
     exponent is attained and the grown part's term is not slack; `head_random_part_small`: the random part alone is
     ≤ 3/N.
   * `routedGrownDelta`, `routed_run`, `routed_grown_upper`: the head's op marked routed (`supportOver` set; no route
     is executed and `qg` is still the plain head's G 1) meets `grownDelta_linear`'s routed branch (an aligned update
     has no own terms, so nothing is emitted).
   What it does not show: a grown part produced by training (here a constant matrix; its alignment with the input is
   what makes n entries of size N^-1 add to Θ(1)), nor the delta rule's action claim for the structures a real
   pretraining run has (the aligned reading is the hypothesis `hid` of `grownDelta_linear`, met here exactly). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.GrownBridge
import TensorEngine.Proofs.RuleCheck.Link4
import TensorEngine.Proofs.RuleCheck.WitnessNet

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

namespace GrownWitness

/-- The head's input: the constant vector 1 over its fan-in. -/
def X : ∀ N, WΩ N → Fin (wn2 N) → ℝ := fun _ _ _ => 1

/-- Its input changes: none. -/
def DX : Fin 4 → ∀ N, WΩ N → Fin (wn2 N) → ℝ := fun _ _ _ _ => 0

/-- The grown part: every entry N^-1. -/
noncomputable def gc : ℝ → ℝ := fun N => N ^ (-1 : ℝ)

noncomputable def Gm : ∀ N, WΩ N → Fin (wn3 N) → Fin (wn2 N) → ℝ := fun N _ _ _ => gc N

/-- The init part: Rademacher rows with entries N^-1 (the layer `witnessNet.L3` uses). -/
noncomputable abbrev L : LinLayer WΩ wn3 wn2 := radLayer idx3 sd3

/-- The pretrained weight: init part plus grown part. -/
noncomputable def Wfull : ∀ N, WΩ N → Fin (wn3 N) → Fin (wn2 N) → ℝ := fun N ω i j => L.W0 N i j ω + Gm N ω i j

/-- The head op: a linear map with fan-in `width` and one output, its parameter `head`. -/
def headOp : OpInfo := { kind := "linear", paramName := some "head", paramFanIn := Mlp2.width 1,
                         paramFanOut := Exp.one }

/-- Its parameter's scales: init N^-1, no update, grown part N^-1 (`Param.pretrained`). -/
def headP : Option ParamScales := some ⟨some (Mlp2.width (-1)), none, some (Mlp2.width (-1))⟩

def headCtx : Ctx := { factor := some Exp.one }

/-! ### The model's value -/

/-- The model's forward terms: the random part's N^(-1/2) and the grown part's N^0. -/
theorem head_forward_terms :
    (forward headOp [Exp.one] headP headCtx).run {} =
      .ok ([Mlp2.width (-1 / 2), Exp.one], {}) := by
  decide +kernel

theorem head_prim_terms :
    (forwardPrim headOp [Exp.one] headP headCtx).run {} = .ok ([Mlp2.width (-1 / 2)], {}) := by
  decide +kernel

/-- The model's exponent of the head's logits: Θ(1). Without the grown part's term the same rule gives N^(-1/2). -/
theorem head_forward_exponent :
    (forwardNode headOp [0] headP headCtx).rule [Exp.one] = some Exp.one := by
  decide +kernel

/-! ### The executed network -/

theorem X_ms (N : ℝ) (hN : 1 ≤ N) : EQ WΩ wn2 X N = 1 := by
  have hn : (0 : ℝ) < wn2 N := by exact_mod_cast wn1_pos N
  have h1 : ∀ ω : WΩ N, Ops.meanSquare (wn2 N) (X N ω) = 1 := fun ω => by
    rw [Ops.meanSquare_eq]
    simp only [X, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact div_self hn.ne'
  unfold EQ
  simp [h1]

/-- `y_i = n N^-1` for the grown part alone. -/
theorem Gx (N : ℝ) (ω : WΩ N) (i : Fin (wn3 N)) :
    linRV wn3 wn2 (fun _ => 1) Gm X N ω i = (wn2 N : ℝ) * gc N := by
  simp [linRV, Ops.linear_apply, Gm, X]

theorem ms_const (n : ℕ) (hn : 0 < n) (c : ℝ) : Ops.meanSquare n (fun _ : Fin n => c) = c ^ 2 := by
  rw [Ops.meanSquare_eq]
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

theorem qg_eq (N : ℝ) : EQ WΩ wn3 (linRV wn3 wn2 (fun _ => 1) Gm X) N = ((wn2 N : ℝ) * gc N) ^ 2 := by
  have h1 : ∀ ω : WΩ N, Ops.meanSquare (wn3 N) (linRV wn3 wn2 (fun _ => 1) Gm X N ω) = ((wn2 N : ℝ) * gc N) ^ 2 :=
    fun ω => by
      have : linRV wn3 wn2 (fun _ => 1) Gm X N ω = fun _ => (wn2 N : ℝ) * gc N := funext (Gx N ω)
      rw [this, ms_const _ (wn3_pos N)]
  unfold EQ
  simp [h1]

theorem gc_pos (N : ℝ) (hN : 1 ≤ N) : 0 < gc N := Real.rpow_pos_of_pos (by linarith) _

theorem gc_sq (N : ℝ) (hN : 1 ≤ N) : gc N ^ 2 = N ^ (2 * ((-1 : ℚ) : ℝ)) := by
  unfold gc
  rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  norm_num

theorem upper_gc : Upper wA wr (fun N => gc N ^ 2) (Mlp2.width (-1)) := by
  refine ⟨1, fun N hN => le_of_eq ?_⟩
  beta_reduce
  rw [val_width, gc_sq N hN, one_mul]

theorem n_upper_sq : Upper wA wr (fun N => (wn2 N : ℝ) ^ 2) (Mlp2.width 1) := by
  obtain ⟨c1, c2, hc1, hc2, h⟩ := sizeTheta_wn1
  refine ⟨c2 ^ 2, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  have h2 := (h N hN).2
  rw [val_width] at h2 ⊢
  have e1 : N ^ ((1 : ℚ) : ℝ) = N := by simp
  have e2 : N ^ (2 * ((1 : ℚ) : ℝ)) = N ^ 2 := by
    rw [show (2 * ((1 : ℚ) : ℝ)) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
  rw [e1] at h2
  rw [e2]
  have h0 : (0 : ℝ) ≤ (wn2 N : ℝ) := Nat.cast_nonneg _
  calc (wn2 N : ℝ) ^ 2 ≤ (c2 * N) ^ 2 := by gcongr; exact h2
    _ = c2 ^ 2 * N ^ 2 := by ring

/-- The pointwise bound on a sum: ms(a + b) ≤ 2 (ms a + ms b). -/
theorem ms_add2_le (n : ℕ) (a b : Fin n → ℝ) :
    Ops.meanSquare n (fun i => a i + b i) ≤ 2 * (Ops.meanSquare n a + Ops.meanSquare n b) := by
  simp only [Ops.meanSquare_eq]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  rw [← add_div, mul_div_assoc']
  apply div_le_div_of_nonneg_right _ hn
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  nlinarith [sq_nonneg (a i - b i)]

theorem Wfull_out (N : ℝ) (ω : WΩ N) (i : Fin (wn3 N)) :
    linRV wn3 wn2 (fun _ => 1) Wfull X N ω i =
      linRV wn3 wn2 (fun _ => 1) L.W0' X N ω i + linRV wn3 wn2 (fun _ => 1) Gm X N ω i := by
  simp [linRV, Ops.linear_apply, Wfull, LinLayer.W0', add_mul, Finset.sum_add_distrib]

/-- The random part's claims (Rademacher rows, constant input): the hypotheses of `LINEAR_INIT_FORWARD`. -/
theorem head_claims :
    L.Claims wA wr X DX (Mlp2.width (-1)) Exp.one Exp.one Exp.one (Mlp2.width 1) (Mlp2.width (1 / 2))
      [Mlp2.width 1] := by
  have hidx3 : ∀ N i j j', idx3 N i j = idx3 N i j' → j = j' := fun N i j j' h => by simpa [idx3] using h
  exact radLayer_claims idx3 hidx3 sd3 X DX (Mlp2.width (-1)) Exp.one Exp.one Exp.one (Mlp2.width 1)
    (Mlp2.width (1 / 2)) [Mlp2.width 1] wn3_pos wn1_pos sizeTheta_wn1 upper_sd3 upper_one_sq
    (fun N i => indepFun_const_right _ (fun _ => (1 : ℝ)))
    (fun c N i => indepFun_const_right _ (fun _ => (0 : ℝ)))

noncomputable abbrev qb : ℝ → ℝ := EQ WΩ wn3 (fun N ω => Ops.linear ((fun _ => (1 : ℝ)) N) (fun i j => L.W0 N i j ω) (X N ω))
noncomputable abbrev qg : ℝ → ℝ := EQ WΩ wn3 (linRV wn3 wn2 (fun _ => 1) Gm X)
noncomputable abbrev qy : ℝ → ℝ := EQ WΩ wn3 (linRV wn3 wn2 (fun _ => 1) Wfull X)

/-- The grown part's action bound (`hid` of `grownDelta_linear`, aligned): n entries of size N^-1 on the input 1. -/
theorem qg_le (N : ℝ) (hN : 1 ≤ N) : qg N ≤ 1 * ((wn2 N : ℝ) ^ 2 * ((1 : ℝ) ^ 2 * gc N ^ 2 * EQ WΩ wn2 X N)) := by
  change EQ WΩ wn3 (linRV wn3 wn2 (fun _ => 1) Gm X) N ≤ _
  rw [qg_eq, X_ms N hN]
  nlinarith [sq_nonneg ((wn2 N : ℝ) * gc N)]

/-- `grownDelta_linear` for a head-shaped op (aligned update, gain and propagation gain `width`). -/
theorem alignedGrownDelta {op : OpInfo} (hk : op.kind = "linear")
    (hst : structureOf op headCtx.assumptions = pure "aligned") (hrank : rankOf op headCtx.assumptions = pure none)
    (hug : updateGains (fans op).1 (fans op).2 "aligned" (positionsOf op) none = pure [Mlp2.width 1])
    (hpg : propagationGain (fans op).1 (propFanOut op) (shareOf op headCtx.assumptions) = pure (Mlp2.width 1)) :
    GrownDelta wA wr op (Mlp2.width (-1)) (Mlp2.width (-1)) headCtx [EQ WΩ wn2 X] qg :=
  grownDelta_linear (k := Exp.one) (qmu := fun N => gc N ^ 2) (kk := fun _ => (1 : ℝ) ^ 2)
    (Gq := fun N => (wn2 N : ℝ) ^ 2) hk hst hrank (by simpa [linearUpdateGains, selectedLinearGains] using hug)
    rfl hpg upper_gc upper_one_sq (upperSum_single n_upper_sq)
    ⟨EQ_nonneg _ _, fun N _ => sq_nonneg _, fun N _ => sq_nonneg _, fun N _ => sq_nonneg _⟩ 1 qg_le

theorem X_upper : Upper wA wr (EQ WΩ wn2 X) Exp.one := ⟨1, fun N hN => by rw [X_ms N hN]; simp [val_one']⟩

theorem headFwdHyp : FwdHyp wA wr headOp headP headCtx [EQ WΩ wn2 X] qy := by
  have hb : FwdHypPrim wA wr headOp headP headCtx [EQ WΩ wn2 X] qb := by
    have := fwdHyp_linearInit_of_claim (A := wA) (r := wr) (op := headOp) (σ := Mlp2.width (-1)) (k := Exp.one)
      (μ := none) (g := some (Mlp2.width (-1))) (ctx := headCtx) rfl rfl (by decide) (rest := [])
      wn3 wn2 wn3_pos (fun _ => 1) sd3 L.W0 X head_claims.hW2 head_claims.hX2 head_claims.horth head_claims.hsd
      head_claims.hind sizeTheta_wn1 upper_sd3 upper_one_sq
    exact this
  have hd := alignedGrownDelta (op := headOp) rfl rfl rfl
    (eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
    (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))
  refine FwdHyp.grown (by decide) hb hd ⟨EQ_nonneg _ _, EQ_nonneg _ _⟩ 2 (fun N hN => ?_)
  have hle := EQ_le_two (Ω := WΩ) (m := wn3) (n := wn3)
    (linRV wn3 wn2 (fun _ => 1) Wfull X)
    (fun N ω => Ops.linear ((fun _ => (1 : ℝ)) N) (fun i j => L.W0 N i j ω) (X N ω))
    (linRV wn3 wn2 (fun _ => 1) Gm X) (msInt_finite _) (msInt_finite _) 2 (by norm_num) N (fun ω => by
      have e : linRV wn3 wn2 (fun _ => 1) Wfull X N ω =
          fun i => Ops.linear ((fun _ => (1 : ℝ)) N) (fun i j => L.W0 N i j ω) (X N ω) i +
            linRV wn3 wn2 (fun _ => 1) Gm X N ω i := by
        funext i
        rw [Wfull_out]
        rfl
      rw [e]
      exact ms_add2_le _ _ _)
  exact hle

/-- By the node theorem: the logits' second moment is at most a constant along the ray. -/
theorem head_logits_upper : Upper wA wr qy Exp.one := by
  have hloc := forwardNode_localSound (A := wA) (r := wr) wr_nonneg headFwdHyp [0]
  exact hloc [Exp.one] Exp.one head_forward_exponent (List.Forall₂.cons X_upper List.Forall₂.nil)

/-! ### The head under a route -/

/-- The head's op marked routed (`support_over` set, either `private_input`); no route is executed. -/
def routedOp (pv : Bool) : OpInfo := { headOp with supportOver := some (Mlp2.width 1), privateInput := pv }

theorem routed_ug (pv : Bool) : updateGains (fans (routedOp pv)).1 (fans (routedOp pv)).2 "aligned"
    (positionsOf (routedOp pv)) none = pure [Mlp2.width 1] :=
  eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by cases pv <;> decide +kernel)

theorem routed_pg (pv : Bool) : propagationGain (fans (routedOp pv)).1 (propFanOut (routedOp pv))
    (shareOf (routedOp pv) headCtx.assumptions) = pure (Mlp2.width 1) :=
  eq_pure_of_run (pureLike_propagationGain _ _ _) (by cases pv <;> decide +kernel)

/-- `grownDelta_linear`'s routed branch for the routed head (aligned: its gains are all coherent, no own part). -/
theorem routedGrownDelta (pv : Bool) :
    GrownDelta wA wr (routedOp pv) (Mlp2.width (-1)) (Mlp2.width (-1)) headCtx [EQ WΩ wn2 X] qg :=
  alignedGrownDelta rfl rfl rfl (routed_ug pv) (routed_pg pv)

/-- The routed delta call `GrownDelta` quantifies over succeeds (by `delta_linear_split_shared_run`): one coherent
    term g + gain + factor + x = N^0 in the shared channel and nothing emitted, on either `private_input`. -/
theorem routed_run (pv : Bool) :
    (withEmits (delta (routedOp pv) [Exp.one] [none] (some ⟨some (Mlp2.width (-1)), some (Mlp2.width (-1)), none⟩)
      { headCtx with channel := "shared" })).run {} = .ok ([Exp.one], {}) := by
  have h := delta_linear_split_shared_run (routedOp pv) rfl _ rfl { headCtx with channel := "shared" } rfl "aligned" rfl
    none rfl [Mlp2.width 1] [] (by simpa [selectedLinearGains, updateGainsPart] using routed_ug pv)
    (by simp [updateGainsPart])
    (Mlp2.width 1) (routed_pg pv) Exp.one rfl Exp.one (Mlp2.width (-1)) (Mlp2.width (-1)) [] [] {}
  have he : (((Mlp2.width (-1)).add (Mlp2.width 1)).add Exp.one).add Exp.one = Exp.one := by decide +kernel
  cases pv <;> simp [withEmits, StateT.run_bind, h, he]

/-- The routed head's grown action is at most a constant, by its `GrownDelta` on the run above (attained: `qg_eq`
    gives it as (n N^-1)²). -/
theorem routed_grown_upper (pv : Bool) : Upper wA wr qg Exp.one :=
  upper_of_upperSum wr_nonneg (routedGrownDelta pv [Exp.one] (List.Forall₂.cons X_upper .nil) {} [Exp.one] {}
    (routed_run pv)) rfl

/-- The logits' second moment is at least 1: E y² ≥ (n N^-1)² ≥ 1 (the random part has mean zero). -/
theorem head_logits_lower (N : ℝ) (hN : 1 ≤ N) : 1 ≤ qy N := by
  show 1 ≤ EQ WΩ wn3 (linRV wn3 wn2 (fun _ => 1) Wfull X) N
  unfold EQ
  have hn : N ≤ (wn2 N : ℝ) := by
    show N ≤ ((⌈N⌉₊ + 1 : ℕ) : ℝ)
    push_cast; linarith [Nat.le_ceil N]
  set a : ℝ := (wn2 N : ℝ) * gc N with ha
  have ha1 : 1 ≤ a := by
    have h1 : gc N * N = 1 := by
      unfold gc
      rw [← Real.rpow_add_one (by linarith)]
      norm_num
    calc (1 : ℝ) = gc N * N := h1.symm
      _ ≤ gc N * wn2 N := mul_le_mul_of_nonneg_left hn (gc_pos N hN).le
      _ = a := by rw [ha]; ring
  -- row i: y_i = a + Z_i with Z_i = Σ_j N^-1 ε_ij of mean 0, so E ms(y) ≥ a² + 2 a avg_i E Z_i = a²
  let Zi : Fin (wn3 N) → WΩ N → ℝ := fun i ω => ∑ j : Fin (wn2 N), sd3 N * coin (idx3 N i j) ω
  have hy : ∀ ω i, linRV wn3 wn2 (fun _ => 1) Wfull X N ω i = a + Zi i ω := fun ω i => by
    simp [linRV, Ops.linear_apply, Wfull, Gm, X, radLayer, Zi, ha, Finset.sum_add_distrib, Finset.sum_const,
      mul_comm]
    ring
  have hEZ : ∀ i, ∫ ω, Zi i ω ∂(volume : Measure (WΩ N)) = 0 := fun i => by
    simp only [Zi]
    rw [integral_finset_sum _ fun j _ => Integrable.of_finite]
    simp [integral_const_mul, volume_WΩ, integral_coin]
  have hm : (0 : ℝ) < wn3 N := by exact_mod_cast wn3_pos N
  have hpt : ∀ ω, a ^ 2 + 2 * a * ((∑ i, Zi i ω) / (wn3 N : ℝ)) ≤
      Ops.meanSquare (wn3 N) (linRV wn3 wn2 (fun _ => 1) Wfull X N ω) := fun ω => by
    rw [Ops.meanSquare_eq]
    simp only [hy ω]
    have hs : (wn3 N : ℝ) * a ^ 2 + 2 * a * ∑ i, Zi i ω ≤ ∑ i, (a + Zi i ω) ^ 2 := by
      have h : ∀ i ∈ (Finset.univ : Finset (Fin (wn3 N))), a ^ 2 + 2 * a * Zi i ω ≤ (a + Zi i ω) ^ 2 :=
        fun i _ => by nlinarith [sq_nonneg (Zi i ω)]
      have := Finset.sum_le_sum h
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Finset.mul_sum] at this
      simpa [nsmul_eq_mul] using this
    rw [← sub_nonneg]
    have e : (∑ i, (a + Zi i ω) ^ 2) / (wn3 N : ℝ) - (a ^ 2 + 2 * a * ((∑ i, Zi i ω) / (wn3 N : ℝ))) =
        ((∑ i, (a + Zi i ω) ^ 2) - ((wn3 N : ℝ) * a ^ 2 + 2 * a * ∑ i, Zi i ω)) / (wn3 N : ℝ) := by
      field_simp
    rw [e]
    exact div_nonneg (by linarith) hm.le
  have hint : ∫ ω, (a ^ 2 + 2 * a * ((∑ i, Zi i ω) / (wn3 N : ℝ))) ∂(volume : Measure (WΩ N)) ≤
      ∫ ω, Ops.meanSquare (wn3 N) (linRV wn3 wn2 (fun _ => 1) Wfull X N ω) ∂(volume : Measure (WΩ N)) :=
    integral_mono Integrable.of_finite Integrable.of_finite hpt
  have hlow : ∫ ω, (a ^ 2 + 2 * a * ((∑ i, Zi i ω) / (wn3 N : ℝ))) ∂(volume : Measure (WΩ N)) = a ^ 2 := by
    rw [integral_add (integrable_const _) Integrable.of_finite, integral_const]
    have : ∫ ω, 2 * a * ((∑ i, Zi i ω) / (wn3 N : ℝ)) ∂(volume : Measure (WΩ N)) = 0 := by
      rw [integral_const_mul, integral_div, integral_finset_sum _ fun i _ => Integrable.of_finite]
      simp [hEZ]
    rw [this]
    simp
  rw [hlow] at hint
  nlinarith

/-- The random part alone: E ms(W0 x) = n N^-2 ≤ 3 / N, N^(-1/2) in RMS, as the model's primitive-only terms say. -/
theorem head_random_part_small (N : ℝ) (hN : 1 ≤ N) : qb N ≤ 3 / N := by
  have hc := head_claims
  have hn := sizeTheta_wn1
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn
  have e := EQ_linear_init wn3 wn2 (fun _ => 1) sd3 L.W0 X N (by exact_mod_cast wn3_pos N)
    (by exact_mod_cast wn1_pos N) (fun i j => hc.hW2 N i j) (fun j => hc.hX2 N j) (hc.horth N) (hc.hsd N) (hc.hind N)
  have hq : qb N = (1 : ℝ) ^ 2 * sd3 N ^ 2 * ((wn2 N : ℝ) * EQ WΩ wn2 X N) := e
  rw [hq, X_ms N hN]
  have hb' := (hb N hN).2
  rw [val_width] at hb'
  simp only [Rat.cast_one, Real.rpow_one] at hb'
  have hs : sd3 N ^ 2 = N ^ (-2 : ℝ) := by
    unfold sd3
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
    norm_num
  rw [hs]
  have hN0 : 0 < N := by linarith
  have : N ^ (-2 : ℝ) = (N ^ 2)⁻¹ := by rw [Real.rpow_neg hN0.le]; norm_num
  rw [this]
  have hc2' : (wn2 N : ℝ) ≤ 3 * N := by
    have := hb' ; simp only [wn2, wn1] at this ⊢; push_cast; linarith [Nat.ceil_lt_add_one hN0.le]
  calc (1 : ℝ) ^ 2 * (N ^ 2)⁻¹ * ((wn2 N : ℝ) * 1) = (wn2 N : ℝ) / N ^ 2 := by ring
    _ ≤ 3 * N / N ^ 2 := by gcongr
    _ = 3 / N := by field_simp

end GrownWitness

end TensorEngine.Rules
