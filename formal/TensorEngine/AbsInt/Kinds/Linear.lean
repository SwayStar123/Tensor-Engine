/- Local soundness of a linear op at init under `Pre.freshGaussianLinear`: the generated rule's exponent
   (claims.LINEAR_INIT_FORWARD, read through `forwardNode_ok` as in `forward_linear_init_sound`) and the executed op's
   exact second moment (`linear_init_forward_identity_holds`), E ms(y) = k² s² n_in E ms(x), give the two-sided
   certificate `linearκ`. -/
import Mathlib.Probability.Independence.InfinitePi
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

/-- **A linear-forward op at init is locally sound** under `Pre.freshGaussianLinear C`: on an input within a
    certificate of exponent `x`, the executed `Ops.linear` is within the certificate of the engine's generated forward
    rule (exponent σ + fan_in/2 + x + factor) with the constants `linearκ C`: upper `b sHi kHi hi`, lower
    `a sLo kLo lo` when the input's is declared, threshold `max N0 C.N0`. -/
theorem linearForward_init_kindSound {kind : String}
    (hkind : ∃ rs, Gen.forwardRules kind = some rs ∧ rs.forward = Gen.linearForward) (C : LinearConsts) :
    KindSound kind (freshGaussianLinear (Ω := Ω) C) := by
  intro A r _ asm n μ ins od hk hpre cs c hcs hc
  obtain ⟨d, v, σ, k, mu, g, kf, s, W, hd, hv, hp, hng, hf, hcoh, hexec, hκ, hμ, ha, hsLo, hkLo, hrows, hb⟩ := hpre
  have := hμ
  rw [hd, hv] at hcs
  obtain ⟨cx, rfl, hcx⟩ : ∃ cx, cs = [cx] ∧ Conc A r asm μ d v cx := by
    cases hcs with
    | cons h1 h2 => cases h2; exact ⟨_, rfl, h1⟩
  simp only [Node.certify, Node.rule, hp, hκ, List.map_cons, List.map_nil, Option.map_eq_some_iff] at hc
  obtain ⟨e, he, rfl⟩ := hc
  rw [hp] at hng
  have hval := linear_init_rule_val (A := A) (r := r) (hk ▸ hkind) hng hf hcoh he
  simp only [hv, hexec, List.map_cons, List.map_nil]
  intro hasm
  obtain ⟨hxint, hxhold⟩ := hcx fun t ht => hasm t (by simp [Cert.of, List.mem_eraseDups, ht])
  refine ⟨fun N hN => (linear_ems (hrows N hN)).1, fun l hl => ?_, fun N hN hN0 => ?_⟩
  · simp only [Cert.of, linearκ, Option.map_eq_some_iff] at hl
    obtain ⟨l', hl', rfl⟩ := hl
    have := hxhold.1 l' hl'
    positivity
  simp only [Cert.of, linearκ, max_le_iff] at hN0 ⊢
  obtain ⟨hm, hnlo, hnhi, hslo, hshi, hklo, hkhi⟩ := hb N hN hN0.2
  obtain ⟨hxhi, hxlo⟩ := hxhold.2 N hN hN0.1
  have hN' : 0 < N := by linarith
  set vf := val A r (fans n.op.op).1
  have hP : N ^ (2 * val A r e)
      = N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r cx.exp) * N ^ (2 * val A r k) := by
    rw [hval, ← Real.rpow_add hN', ← Real.rpow_add hN', ← Real.rpow_add hN']
    ring_nf
  have hn : 0 < d N := by
    have : (0 : ℝ) < d N := lt_of_lt_of_le (by positivity) hnlo
    exact_mod_cast this
  have hq := (linear_ems (kf := kf) (hrows N hN)).2 hm hn
  have hqx := ems_nonneg μ d v N
  have hPσ : 0 ≤ N ^ (2 * val A r σ) := by positivity
  have hPf : 0 ≤ N ^ vf := by positivity
  have hPx : 0 ≤ N ^ (2 * val A r cx.exp) := by positivity
  have hPk : 0 ≤ N ^ (2 * val A r k) := by positivity
  rw [hq, hP]
  refine ⟨?_, fun l hl => ?_⟩
  · have h1 : kf N ^ 2 * s N ^ 2 ≤ C.kHi * N ^ (2 * val A r k) * (C.sHi * N ^ (2 * val A r σ)) :=
      mul_le_mul hkhi hshi (sq_nonneg _) ((sq_nonneg _).trans hkhi)
    have h2 : (d N : ℝ) * ems μ d v N ≤ C.b * N ^ vf * (cx.hi * N ^ (2 * val A r cx.exp)) :=
      mul_le_mul hnhi hxhi hqx ((Nat.cast_nonneg _).trans hnhi)
    calc kf N ^ 2 * s N ^ 2 * (d N * ems μ d v N)
        ≤ C.kHi * N ^ (2 * val A r k) * (C.sHi * N ^ (2 * val A r σ)) *
            (C.b * N ^ vf * (cx.hi * N ^ (2 * val A r cx.exp))) :=
          mul_le_mul h1 h2 (mul_nonneg (Nat.cast_nonneg _) hqx) ((mul_nonneg (sq_nonneg _) (sq_nonneg _)).trans h1)
      _ = _ := by ring
  · simp only [Option.map_eq_some_iff] at hl
    obtain ⟨l', hl', rfl⟩ := hl
    have hl0 := hxhold.1 l' hl'
    have h1 : C.kLo * N ^ (2 * val A r k) * (C.sLo * N ^ (2 * val A r σ)) ≤ kf N ^ 2 * s N ^ 2 :=
      mul_le_mul hklo hslo (by positivity) (sq_nonneg _)
    have h2 : C.a * N ^ vf * (l' * N ^ (2 * val A r cx.exp)) ≤ (d N : ℝ) * ems μ d v N :=
      mul_le_mul hnlo (hxlo l' hl') (by positivity) (Nat.cast_nonneg _)
    calc C.a * C.sLo * C.kLo * l' * (N ^ (2 * val A r σ) * N ^ vf * N ^ (2 * val A r cx.exp) * N ^ (2 * val A r k))
        = C.kLo * N ^ (2 * val A r k) * (C.sLo * N ^ (2 * val A r σ)) *
            (C.a * N ^ vf * (l' * N ^ (2 * val A r cx.exp))) := by ring
      _ ≤ _ := mul_le_mul h1 h2 (by positivity) (mul_nonneg (sq_nonneg _) (sq_nonneg _))

/-- **A linear op at init is locally sound** under `Pre.freshGaussianLinear C` (`linearForward_init_kindSound`). -/
theorem linear_init_kindSound (C : LinearConsts) : KindSound "linear" (freshGaussianLinear (Ω := Ω) C) :=
  linearForward_init_kindSound ⟨_, rfl, rfl⟩ C

/-- **A grouped op at init is locally sound** under `Pre.freshGaussianLinear C`: its forward rule is linear's. -/
theorem grouped_init_kindSound (C : LinearConsts) : KindSound "grouped" (freshGaussianLinear (Ω := Ω) C) :=
  linearForward_init_kindSound ⟨_, rfl, rfl⟩ C

/-! ### Non-vacuity: Gaussian weights on a growing ray -/

/-- iid N(0, 1) entries `ω (i, j)`. -/
noncomputable def gaussianEntries : Measure (ℕ × ℕ → ℝ) := Measure.infinitePi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure gaussianEntries := by unfold gaussianEntries; infer_instance

/-- Scaled iid standard Gaussians `c ω (g l)` at distinct coordinates: in L², pairwise orthogonal, second moment
    `c²`. -/
theorem gaussian_scaled_row {n : ℕ} (g : Fin n → ℕ × ℕ) (hg : Function.Injective g) (c : ℝ) :
    (∀ l, MemLp (fun ω : ℕ × ℕ → ℝ => c * ω (g l)) 2 gaussianEntries) ∧
      (∀ l l', l ≠ l' → ∫ ω, c * ω (g l) * (c * ω (g l')) ∂gaussianEntries = 0) ∧
      ∀ l, ∫ ω, (c * ω (g l)) ^ 2 ∂gaussianEntries = c ^ 2 := by
  let _ : MeasureSpace (ℕ × ℕ → ℝ) := ⟨gaussianEntries⟩
  have : IsProbabilityMeasure (volume : Measure (ℕ × ℕ → ℝ)) := (inferInstance : IsProbabilityMeasure gaussianEntries)
  have hind : iIndepFun (fun q (ω : ℕ × ℕ → ℝ) => ω q) gaussianEntries :=
    iIndepFun_infinitePi (P := fun _ => gaussianReal 0 1) (X := fun _ => id) fun _ => measurable_id
  have hrow : iIndepFun (fun (l : Fin n) (ω : ℕ × ℕ → ℝ) => ω (g l)) gaussianEntries := hind.precomp hg
  obtain ⟨hL2, hmean, hvar, -⟩ := gaussian_row_hypotheses (n := n) 1 0 (fun l (ω : ℕ × ℕ → ℝ) => ω (g l)) 0
    (fun l => ⟨(measurable_pi_apply (g l)).aemeasurable, Measure.infinitePi_map_eval _ (g l)⟩) hrow
  have horth := uncorrelated_of_iIndepFun _ hL2 hrow hmean
  refine ⟨fun l => (hL2 l).const_mul _, fun l l' h => ?_, fun l => ?_⟩
  · simp only [mul_mul_mul_comm, integral_const_mul]
    rw [show (∫ ω, ω (g l) * ω (g l') ∂gaussianEntries) = 0 from horth l l' h, mul_zero]
  · simp only [mul_pow, integral_const_mul]
    rw [show (∫ ω, ω (g l) ^ 2 ∂gaussianEntries) = 1 from (hvar l).trans NNReal.coe_one, mul_one]

/-- Rows of scaled iid Gaussians `c N ω (g N i l)`, distinct coordinates within a row, against the all-ones input:
    fresh at `N` with second moment `c²`. -/
theorem gaussian_freshRows {d m : ℝ → ℕ} (c : ℝ → ℝ) (g : ℝ → ℕ → ℕ → ℕ × ℕ) {N : ℝ}
    (hg : ∀ i, Function.Injective fun l : Fin (d N) => g N i l) :
    FreshRows gaussianEntries d m (fun _ _ _ => 1) (fun N ω i l => c N * ω (g N i l)) c N :=
  ⟨fun _ => memLp_const 1, fun i =>
    let h := gaussian_scaled_row (fun l : Fin (d N) => g N i l) (hg i) (c N)
    ⟨h.1, h.2.1, h.2.2, indepFun_const_right _ _⟩⟩

/-- The witness's constants: fan-in within `[1, 2] N`, `s²` and `k²` exact, from `N = 1`. -/
def witnessConsts : LinearConsts := ⟨1, 2, 1, 1, 1, 1, 1⟩

/-- `Mlp2`'s hidden linear op `W_h1` (σ = width^(-1/2), fan-in width, factor 1) reading tensor 0, executed with the
    `⌈N⌉ × ⌈N⌉` weights `N^(-1/2) ω (i, j)`. -/
noncomputable def witnessNode : Node (ℕ × ℕ → ℝ) where
  op := (Mlp2.linear "W_h1" 0 (Mlp2.width 1) (Mlp2.width 1) (Mlp2.width (-1/2)) (Mlp2.width (-1)) Exp.one).toFOp
  exec := linearExec (fun N => ⌈N⌉₊) (fun N => ⌈N⌉₊) (fun _ => 1) fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j)
  κ := linearκ witnessConsts

/-- The witness ray: width grows as `N`. -/
abbrev wA : Finset String := {"width"}

theorem val_wwidth (q : ℚ) : val wA (fun _ => 1) (Mlp2.width q) = q := by
  simp [val, Mlp2.width, Exp.get]

/-- **`freshGaussianLinear` is satisfiable on a growing ray**, for any op of σ = width^(-1/2), fan-in width,
    factor 1, no pretrained part and no weight reuse, executed on width `⌈N⌉` with iid Gaussian weights of variance
    `N^(-1)`: on an all-ones input (within the exact certificate of exponent 1) the precondition holds. -/
theorem freshGaussianLinear_gaussian (asm : String → Prop) {n : Node (ℕ × ℕ → ℝ)} {mu g : Option Exp}
    (hp : n.op.p = some ⟨some (Mlp2.width (-1/2)), mu, g⟩) (hng : pretrainedShape n.op.p = false)
    (hf : n.op.ctx.factor = some Exp.one) (hcoh : initCoherent n.op.op n.op.ctx.assumptions = false)
    (hfan : (fans n.op.op).1 = Mlp2.width 1) (hexec : n.exec = witnessNode.exec) (hκ : n.κ = linearκ witnessConsts) :
    freshGaussianLinear witnessConsts wA (fun _ => 1) asm n gaussianEntries
        ⟨[fun N => ⌈N⌉₊], [fun _ _ _ => 1]⟩ (fun N => ⌈N⌉₊) ∧
      Conc wA (fun _ => 1) asm gaussianEntries (fun N => ⌈N⌉₊) (fun _ _ _ => 1) ⟨Exp.one, 1, some 1, 1, []⟩ := by
  have hceil : ∀ N : ℝ, 1 ≤ N → 0 < ⌈N⌉₊ := fun N hN => Nat.ceil_pos.mpr (by linarith)
  have hms1 : ∀ N : ℝ, 1 ≤ N → ms ⌈N⌉₊ (fun _ => (1 : ℝ)) = 1 := fun N hN => by
    have : (⌈N⌉₊ : ℝ) ≠ 0 := by have := hceil N hN; positivity
    simp [ms, this]
  refine ⟨⟨_, _, _, _, _, _, fun _ => 1, fun N => N ^ (-1/2 : ℝ), fun N ω i j => N ^ (-1/2 : ℝ) * ω (i, j), rfl,
    rfl, hp, hng, hf, hcoh, hexec, hκ, inferInstance, one_pos, one_pos, one_pos,
    fun N _ => gaussian_freshRows _ (fun _ i l => (i, l)) fun i l l' h => Fin.ext (by simpa using h),
    fun N hN hN0 => ?_⟩, fun _ => ⟨fun N hN => ?_, fun l hl => ?_, fun N hN _ => ?_⟩⟩
  · have hN' : 0 < N := by linarith
    simp only [hfan, val_wwidth, val_one, mul_zero, Real.rpow_zero, Rat.cast_one, Real.rpow_one, one_mul, one_pow,
      le_refl, and_true, witnessConsts]
    refine ⟨hceil N hN, Nat.le_ceil N, ?_, ?_⟩
    · linarith [Nat.ceil_lt_add_one hN'.le]
    · rw [← Real.rpow_natCast, ← Real.rpow_mul hN'.le]
      norm_num
  · exact (integrable_const 1).congr (Filter.Eventually.of_forall fun _ => (hms1 N hN).symm)
  · simp at hl
    simp [← hl]
  · simp [ems, hms1 N hN]

/-- **`freshGaussianLinear` is satisfiable on a growing ray**: on width `⌈N⌉` with iid Gaussian weights of variance
    `N^(-1)`, the engine's `W_h1` op and an all-ones input (within the exact certificate of exponent 1), the
    precondition holds and the rule certifies the output. -/
theorem freshGaussianLinear_witness (asm : String → Prop) :
    freshGaussianLinear witnessConsts wA (fun _ => 1) asm witnessNode gaussianEntries
        ⟨[fun N => ⌈N⌉₊], [fun _ _ _ => 1]⟩ (fun N => ⌈N⌉₊) ∧
      Conc wA (fun _ => 1) asm gaussianEntries (fun N => ⌈N⌉₊) (fun _ _ _ => 1) ⟨Exp.one, 1, some 1, 1, []⟩ ∧
      ∃ c, witnessNode.certify [⟨Exp.one, 1, some 1, 1, []⟩] = some c := by
  obtain ⟨hpre, hin⟩ := freshGaussianLinear_gaussian (n := witnessNode) asm rfl rfl rfl rfl rfl rfl rfl
  refine ⟨hpre, hin, ?_⟩
  have : ((forwardNode witnessNode.op.op witnessNode.op.inputs witnessNode.op.p witnessNode.op.ctx).rule
      [Exp.one]).isSome = true := by decide +kernel
  exact Option.isSome_iff_exists.mp (by simpa [Node.certify, Node.rule] using this)

end TensorEngine.AbsInt
