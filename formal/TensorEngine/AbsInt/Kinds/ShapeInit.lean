/- Local soundness of the exact and zero-valued transfers at init under `Pre/ShapeInit.lean`: the rule's exponent (via
   `forwardNode_ok`, the generated rules) and the executed op's mean-square identity (`expand_forward_identity_holds`,
   `rope_rotation_identity_holds`), or an output that is exactly zero. -/
import TensorEngine.AbsInt.Kinds.Shape
import TensorEngine.AbsInt.Pre.ShapeInit
import TensorEngine.Proofs.Attention

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} {x e : Exp}

/-- The rule's output exponent for `expand`, `rope` and `keymask` (claims EXPAND_FORWARD, ROPE_ROTATION,
    KEYMASK_RESTRICTION, each `x`): the input's. -/
theorem copy_rule_val (hk : op.kind = "expand" ∨ op.kind = "rope" ∨ op.kind = "keymask")
    (hng : pretrainedShape p = false) (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    val A r e = val A r x := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  rcases hk with hk | hk | hk <;>
    simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, Claims.EXPAND_FORWARD,
      Claims.ROPE_ROTATION, Claims.KEYMASK_RESTRICTION] at hrun <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun) <;>
    simp [maxList] at hm <;> subst hm <;> simp

/-- The rule's output exponent for a zero-initialised `bias` / `score_bias` (claims.ADD_FORWARD with `b` the grown
    part `g`): the componentwise max of the input's and `g`. -/
theorem biasZero_rule_get (hk : op.kind = "bias" ∨ op.kind = "score_bias") {mu : Option Exp} {g : Exp}
    (hp : p = some ⟨none, mu, some g⟩) (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    ∀ z, get e z = max (get x z) (get g z) := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  subst hp
  rw [forward_of_noGrown (by simp [pretrainedShape])] at hrun
  rcases hk with hk | hk <;>
    simp [forwardPrim, hk, nth, need, Claim.exponent, Claim.termValue, Claims.ADD_FORWARD] at hrun <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun) <;>
    simp [maxList] at hm <;> subst hm <;> simp

/-- The rule's output exponent for `spatial_transform`: the input's, its componentwise max with 0 when the op
    inserts a constant. -/
theorem spatial_rule_get (hk : op.kind = "spatial_transform") (hng : pretrainedShape p = false)
    (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    ∀ z, get e z = if op.insertsConstant then max (get x z) 0 else get x z := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  cases hc : op.insertsConstant <;>
    simp [forwardPrim, hk, nth, need, hc] at hrun <;>
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun) <;>
    simp [maxList] at hm <;> subst hm <;> simp

end rule

/-- Equal exponents on every axis have equal values. -/
theorem val_eq_of_get {e x : Exp} (h : ∀ z, get e z = get x z) : val A r e = val A r x := by
  unfold val
  simp only [h]

/-- A certificate holds at any exponent of at least its value, with the same upper constant and threshold, and a
    lower constant only where the values agree. -/
theorem holds_raise {q : ℝ → ℝ} {c0 c : Cert} (h : Holds A r q c0) (hq : ∀ N, 0 ≤ q N)
    (hle : val A r c0.exp ≤ val A r c.exp) (hhi : c.hi = c0.hi) (hN0 : c.N0 = c0.N0)
    (hlo : ∀ l, c.lo = some l → c0.lo = some l ∧ val A r c.exp = val A r c0.exp) : Holds A r q c := by
  refine ⟨fun l hl => h.1 l (hlo l hl).1, fun N hN hN' => ?_⟩
  obtain ⟨hu, hl⟩ := h.2 N hN (hN0 ▸ hN')
  refine ⟨hu.trans ?_, fun l hl' => ?_⟩
  · rw [hhi]
    exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by linarith)) (h.hi_nonneg hq)
  · obtain ⟨h1, h2⟩ := hlo l hl'
    rw [h2]
    exact hl l h1

/-- Law facts at an exponent value hold at any larger one. -/
theorem lawHolds_raise {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {e e' N0 : ℝ} {L : Law}
    (h : LawHolds μ d v e N0 L) (hle : e ≤ e') : LawHolds μ d v e' N0 L := by
  refine ⟨fun M hM N hN hN0 => ?_, fun T hT N hN hN0 => ?_⟩
  · obtain ⟨hi, h4⟩ := h.1 M hM N hN hN0
    exact ⟨hi, h4.trans (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by linarith))
      (m4_nonneg h hM))⟩
  · obtain ⟨ρ, hρ⟩ := h.2 T hT N hN hN0
    have hmono : ENNReal.ofReal (T * N ^ (2 * e)) ≤ ENNReal.ofReal (T * N ^ (2 * e')) := by
      rcases le_or_gt 0 T with hT0 | hT0
      · exact ENNReal.ofReal_le_ofReal
          (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by linarith)) hT0)
      · rw [ENNReal.ofReal_of_nonpos (mul_nonpos_iff.mpr (Or.inr ⟨hT0.le, Real.rpow_nonneg (by linarith) _⟩))]
        exact zero_le
    exact ⟨ρ, fun i hi => ⟨(hρ i hi).1, (hρ i hi).2.1, (hρ i hi).2.2.trans (by gcongr)⟩⟩

/-- **An output that is exactly zero** lies within any certificate of upper constant 0, no lower constant and entry
    fourth moment 0, whatever its exponent, threshold and sources. -/
theorem concF_zero {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} {od : ℝ → ℕ}
    {w : ℝ → Ω → ℕ → ℝ} {c : Cert} (hw : ∀ N ω i, w N ω i = 0) (hhi : c.hi = 0) (hlo : c.lo = none)
    (hlaw : c.law = { m4 := some 0 }) : ConcF A r asm S μ od w c := by
  obtain rfl : w = fun _ _ _ => 0 := funext fun N => funext fun ω => funext (hw N ω)
  have hms : ∀ N, (fun ω : Ω => ms (od N) ((fun _ _ _ => (0 : ℝ)) N ω)) = fun _ => 0 := fun N => by
    funext ω
    simp [ms]
  refine ⟨fun _ => ⟨fun N _ => by rw [hms]; exact integrable_zero _ _ _,
    ⟨by simp [hlo], fun N _ _ => ⟨by simp [ems, hms, hhi], by simp [hlo]⟩⟩⟩, fun _ => ⟨⟨fun M hM N _ _ => ?_,
      fun T hT => by simp [hlaw] at hT⟩, ?_, fun _ _ => measurable_const⟩⟩
  · simp only [hlaw, Option.some.injEq] at hM
    subst hM
    have h4 : (fun ω : Ω => ms4 (od N) ((fun _ _ _ => (0 : ℝ)) N ω)) = fun _ => 0 := by
      funext ω
      simp [ms4]
    simp [h4]
  · cases c.deps with
    | none => trivial
    | some D => exact depsHold_const S od D fun _ _ => 0

/-- **`zero`** executed as the zero tensor: whatever the rule's exponent, the output is within upper constant 0. -/
theorem zero_kindSound : KindSound "zero" (Pre.zeroTensor (Ω := Ω)) := by
  intro A r _ asm S n μ ins od _ ⟨d, v, hd, hv, hexec, hκ, hlaw⟩ cs c hcs hc
  obtain ⟨c0, e, -, -, -, rfl⟩ := certify_one hd hv hcs hc
  exact concF_zero (fun N ω i => by simp [hexec]) (by simp [Cert.of, hκ, Pre.zeroκ])
    (by simp [Cert.of, hκ, Pre.zeroκ]) (by simp [Cert.of, hlaw, Pre.zeroLaw])

/-- **A zero-initialised `linear`** (`σ` absent, weights `≡ 0`): the executed `Ops.linear` output is zero, so whatever
    the rule's exponent (its zero-init branch reads the grown part), it is within upper constant 0. -/
theorem linearZero_kindSound : KindSound "linear" (Pre.linearZero (Ω := Ω)) := by
  intro A r _ asm S n μ ins od _ ⟨d, v, mu, g, kf, W, hd, hv, _, hexec, hW, hκ, hlaw⟩ cs c hcs hc
  obtain ⟨c0, e, -, -, -, rfl⟩ := certify_one hd hv hcs hc
  exact concF_zero (fun N ω i => by simp [hexec, Pre.linearExec, hW])
    (by simp [Cert.of, hκ, Pre.zeroκ]) (by simp [Cert.of, hκ, Pre.zeroκ]) (by simp [Cert.of, hlaw, Pre.zeroLaw])

/-- **A zero-initialised `bias` / `score_bias`** (`σ` absent, grown part `g`, bias entries `≡ 0`): the executed
    `Ops.biasAdd` returns the input, so its certificate holds at the rule's exponent `max(x, g) ≥ x` with the same
    constants, two-sided when `g ≤ x` componentwise (the max is then `x`), and its law and sources carry over. -/
theorem biasZero_kindSound (k : String) (hk : k = "bias" ∨ k = "score_bias") :
    KindSound k (Pre.biasZero (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hkind ⟨v, mu, g, B, hd, hv, hp, hexec, hB, hκ, hlaw⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hget := biasZero_rule_get (hkind ▸ hk) hp he
  have hle : val A r c0.exp ≤ val A r e := val_mono A r hr fun z => by rw [hget]; exact le_max_left _ _
  have heq : g.le c0.exp = true → val A r e = val A r c0.exp := fun h =>
    val_eq_of_get fun z => by rw [hget, max_eq_left ((le_true_iff _ _).mp h z)]
  have hw : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = v := by
    funext N ω j
    simp [hv, hexec, hB, Ops.biasAdd]
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  rw [hw]
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    refine ⟨hi, holds_raise hh (ems_nonneg μ od v) hle (by simp [Cert.of, hκ, Pre.biasZeroκ])
      (by simp [Cert.of, hκ, Pre.biasZeroκ]) fun l hl => ?_⟩
    simp only [Cert.of, hκ, Pre.biasZeroκ] at hl
    split_ifs at hl with hg
    exact ⟨hl, heq hg⟩
  · obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    exact ⟨by simpa [Cert.of, hκ, hlaw, Pre.biasZeroκ, Pre.passLaw] using lawHolds_raise hl hle,
      n.facts_of_outMeas (outMeas_pass fun N i hi => ⟨i, hi, fun _ => rfl⟩) (.cons ⟨hdp, hm⟩ .nil)⟩

/-- `Σ_{i < od} f(out_i)` of the copies `Ops.expandCopies K` laid out by `ix` is `K Σ_{j < d} f(x_j)`. -/
theorem sum_expandCopies {od d K : ℕ} (ix : Fin od ≃ Fin d × Fin K) (x : ℕ → ℝ) (f : ℝ → ℝ) :
    ∑ i ∈ Finset.range od, f (if h : i < od then
      Ops.expandCopies K (fun j : Fin d => x j) (ix ⟨i, h⟩).1 (ix ⟨i, h⟩).2 else 0) =
      K * ∑ j ∈ Finset.range d, f (x j) := by
  rw [Finset.sum_range, Finset.sum_range]
  simp only [Fin.is_lt, ↓reduceDIte, Fin.eta, Ops.expandCopies]
  rw [Equiv.sum_comp ix (fun jk => f (x jk.1)), Fintype.sum_prod_type]
  simp [Finset.mul_sum]

/-- **`expand`** executed as the copies of `Ops.expandCopies` (every entry `K ≥ 1` times, any layout): the mean square
    and entry fourth moment are kept exactly and the entries are input entries, so the input's certificate (two-sided
    if the input's is) and law hold unchanged at the rule's exponent. -/
theorem expand_kindSound : KindSound "expand" (Pre.expandRepeat (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, K, ix, hd, hv, hng, hK, hexec, hκ, hlaw⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hval := copy_rule_val (A := A) (r := r) (Or.inl hkind) hng he
  have hod : ∀ N, (od N : ℝ) = d N * K N := fun N => by
    have h := Fintype.card_congr (ix N)
    simp only [Fintype.card_fin, Fintype.card_prod] at h
    exact_mod_cast h
  have hpow : ∀ (k : ℕ) N ω, (∑ i ∈ Finset.range (od N), (if h : i < od N then Ops.expandCopies (K N)
      (fun j : Fin (d N) => v N ω j) (ix N ⟨i, h⟩).1 (ix N ⟨i, h⟩).2 else 0) ^ k) / od N =
      (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N := fun k N ω => by
    rw [sum_expandCopies (ix N) (v N ω) (· ^ k), hod, mul_comm (d N : ℝ)]
    exact mul_div_mul_left _ _ (Nat.cast_ne_zero.mpr (hK N).ne')
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.passLaw]
  exact ⟨conc_pass h0.1 (fun N ω => hpow 2 N ω) hval rfl rfl rfl (stated_sub (List.Subset.refl _)),
    facts_pass h0.2 (fun N ω => hpow 4 N ω) (fun N i hi => ⟨(ix N ⟨i, hi⟩).1, (ix N ⟨i, hi⟩).1.2,
      fun ω => by simp [hi, Ops.expandCopies]⟩) hval le_rfl rfl (stated_sub (List.Subset.refl _)) rfl⟩

/-- `Ops.rope` is continuous in its input, entry by entry. -/
theorem continuous_rope (base : ℝ) (t h : ℕ) (f : Fin (h + h)) :
    Continuous fun x : Fin (h + h) → ℝ => Ops.rope base t h x f := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) f
  · simp only [Ops.rope_left]
    fun_prop
  · simp only [Ops.rope_right]
    fun_prop

/-- A rotation of a pair at most doubles its entry fourth moment: `u⁴ + w⁴ ≤ (u² + w²)² = (a² + b²)² ≤ 2 (a⁴ + b⁴)`. -/
theorem rot_pow_four_le (a b c s : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    (a * c - b * s) ^ 4 + (a * s + b * c) ^ 4 ≤ 2 * (a ^ 4 + b ^ 4) := by
  have huw : (a * c - b * s) ^ 2 + (a * s + b * c) ^ 2 = a ^ 2 + b ^ 2 := by linear_combination (a ^ 2 + b ^ 2) * h
  nlinarith [sq_nonneg ((a * c - b * s) * (a * s + b * c)), sq_nonneg (a ^ 2 - b ^ 2)]

/-- RoPE on one row at most doubles `Σ x⁴`. -/
theorem rope_sum_four_le (base : ℝ) (t h : ℕ) (x : Fin (h + h) → ℝ) :
    ∑ f, Ops.rope base t h x f ^ 4 ≤ 2 * ∑ f, x f ^ 4 := by
  rw [Fin.sum_univ_add, Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by
    rw [Ops.rope_left, Ops.rope_right]
    exact rot_pow_four_le _ _ _ _ (Real.cos_sq_add_sin_sq _)

/-- A sum over the `od` entries laid out by `ix` as rows × features, row by row. -/
theorem sum_rows {od P h : ℕ} (ix : Fin od ≃ Fin P × Fin (h + h)) (F : Fin P × Fin (h + h) → ℝ) :
    ∑ i ∈ Finset.range od, (if hi : i < od then F (ix ⟨i, hi⟩) else 0) = ∑ p, ∑ f, F (p, f) := by
  rw [Finset.sum_range]
  simp only [Fin.is_lt, ↓reduceDIte, Fin.eta]
  rw [Equiv.sum_comp ix F, Fintype.sum_prod_type]

/-- The executed RoPE of the rows of `x` (laid out by `ix`, row `p` at position `t p`): its sum of squares is `x`'s
    and its sum of fourth powers at most twice `x`'s. -/
theorem rope_sums {od P h : ℕ} (ix : Fin od ≃ Fin P × Fin (h + h)) (base : ℝ) (t : Fin P → ℕ) (x : ℕ → ℝ) :
    let y : ℕ → ℝ := fun i => if hi : i < od then Ops.rope base (t (ix ⟨i, hi⟩).1) h
      (fun f => x (ix.symm ((ix ⟨i, hi⟩).1, f))) (ix ⟨i, hi⟩).2 else 0
    ∑ i ∈ Finset.range od, y i ^ 2 = ∑ i ∈ Finset.range od, x i ^ 2 ∧
      ∑ i ∈ Finset.range od, y i ^ 4 ≤ 2 * ∑ i ∈ Finset.range od, x i ^ 4 := by
  intro y
  have hx : ∀ k : ℕ, ∑ i ∈ Finset.range od, x i ^ k = ∑ p, ∑ f, x (ix.symm (p, f)) ^ k := fun k => by
    rw [Finset.sum_range, ← Equiv.sum_comp ix.symm, Fintype.sum_prod_type]
  have hy : ∀ k : ℕ, ∑ i ∈ Finset.range od, y i ^ k =
      ∑ p, ∑ f, Ops.rope base (t p) h (fun g => x (ix.symm (p, g))) f ^ k := fun k => by
    rw [← sum_rows ix fun pf => Ops.rope base (t pf.1) h (fun g => x (ix.symm (pf.1, g))) pf.2 ^ k]
    refine Finset.sum_congr rfl fun i hi => ?_
    simp only [y, Finset.mem_range.mp hi, ↓reduceDIte]
  refine ⟨by rw [hx, hy]; exact Finset.sum_congr rfl fun p _ =>
    (rope_rotation_identity_holds base (t p) h (fun g => x (ix.symm (p, g))) 0).1, ?_⟩
  rw [hx, hy, Finset.mul_sum]
  exact Finset.sum_le_sum fun p _ => rope_sum_four_le _ _ _ _

/-- **`rope`** executed as `Ops.rope` on each row (at its own position): a rotation of each feature pair keeps every
    row's sum of squares, so the mean square is kept exactly and the input's certificate (two-sided if the input's
    is) holds unchanged at the rule's exponent; the entry fourth moment at most doubles (`ropeLaw`); the sources are
    the input's. -/
theorem rope_kindSound : KindSound "rope" (Pre.ropeRows (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨v, P, h, ix, base, t, hd, hv, hng, hexec, hκ, hlaw⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hval := copy_rule_val (A := A) (r := r) (Or.inr (Or.inl hkind)) hng he
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  set w : ℝ → Ω → ℕ → ℝ := fun N ω i => if hi : i < od N then Ops.rope (base N) (t N (ix N ⟨i, hi⟩).1) (h N)
    (fun f => v N ω ((ix N).symm ((ix N ⟨i, hi⟩).1, f))) (ix N ⟨i, hi⟩).2 else 0 with hw
  have hsums := fun N ω => rope_sums (ix N) (base N) (t N) (v N ω)
  have hms : ∀ N ω, ms (od N) (w N ω) = ms (od N) (v N ω) := fun N ω => by
    rw [ms, ms, (hsums N ω).1]
  have h4 : ∀ N ω, ms4 (od N) (w N ω) ≤ 2 * ms4 (od N) (v N ω) := fun N ω => by
    rw [ms4, ms4, mul_div_assoc']
    exact div_le_div_of_nonneg_right (hsums N ω).2 (Nat.cast_nonneg _)
  have hout : OutMeas [(od, v)] od w := outMeas_one fun N m hx => measurable_pi_iff.mpr fun i => by
    simp only [hw, Fin.is_lt, ↓reduceDIte, Fin.eta]
    exact ((continuous_rope (base N) (t N (ix N i).1) (h N) (ix N i).2).comp
      (continuous_pi fun g => continuous_apply ((ix N).symm ((ix N i).1, g)))).measurable.comp hx
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.ropeLaw]
  refine ⟨conc_pass h0.1 hms hval rfl rfl rfl hst, fun hasm => ?_⟩
  obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
  obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
  have hl4 := m4e_sound hi hh hl
  obtain ⟨hdw, hmw⟩ := n.facts_of_outMeas hout (.cons ⟨hdp, hm⟩ .nil)
  refine ⟨⟨fun M' hM' N hN hN0 => ?_, fun T hT => by simp at hT⟩, hdw, hmw⟩
  simp only [Option.map_eq_some_iff] at hM'
  obtain ⟨M, hM, rfl⟩ := hM'
  obtain ⟨hi4, hle⟩ := hl4.1 M hM N hN hN0
  have hI : Integrable (fun ω => ms4 (od N) (w N ω)) μ := (hi4.const_mul 2).mono'
    (measurable_ms4 (hmw N hN)).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (ms4_nonneg _ _)]
      exact h4 N ω)
  refine ⟨hI, (integral_mono hI (hi4.const_mul 2) (h4 N)).trans ?_⟩
  rw [integral_const_mul, hval, mul_assoc]
  exact mul_le_mul_of_nonneg_left hle (by norm_num)

/-- An entry of a nonnegative average with an integrable mean is integrable. -/
theorem integrable_entry {μ : Measure Ω} {d : ℕ} {x : Ω → ℕ → ℝ} {g : ℝ → ℝ} (hg0 : ∀ z, 0 ≤ g z)
    (hi : Integrable (fun ω => (∑ j ∈ Finset.range d, g (x ω j)) / d) μ) {j : ℕ} (hj : j < d)
    (hm : AEStronglyMeasurable (fun ω => g (x ω j)) μ) : Integrable (fun ω => g (x ω j)) μ := by
  have hd : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  refine (hi.const_mul d).mono' hm (Filter.Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (hg0 _), mul_div_cancel₀ _ hd]
  exact Finset.single_le_sum (f := fun j => g (x ω j)) (fun _ _ => hg0 _) (Finset.mem_range.mpr hj)

/-- **A selection of entries of one common law** (`Ops.reindex σ`, `od > 0` entries, any map `σ`) has the average of
    `g` of the whole tensor in expectation, and it is integrable. -/
theorem integral_select {μ : Measure Ω} {d od : ℕ} {x : Ω → ℕ → ℝ} {γ : Measure ℝ} (σ : Fin od → Fin d)
    (hod : 0 < od) (hlaw : ∀ j < d, HasLaw (fun ω => x ω j) γ μ) {g : ℝ → ℝ} (hg : Measurable g)
    (hint : ∀ j < d, Integrable (fun ω => g (x ω j)) μ) :
    Integrable (fun ω => (∑ i ∈ Finset.range od,
      g (if h : i < od then Ops.reindex σ (fun j : Fin d => x ω j) ⟨i, h⟩ else 0)) / od) μ ∧
    ∫ ω, (∑ i ∈ Finset.range od, g (if h : i < od then Ops.reindex σ (fun j : Fin d => x ω j) ⟨i, h⟩ else 0)) / od
      ∂μ = ∫ ω, (∑ j ∈ Finset.range d, g (x ω j)) / d ∂μ := by
  have hd : 0 < d := Fin.pos (σ ⟨0, hod⟩)
  have hE : ∀ j < d, ∫ ω, g (x ω j) ∂μ = ∫ z, g z ∂γ := fun j hj =>
    (hlaw j hj).integral_comp hg.aestronglyMeasurable
  have hsum : ∀ ω, ∑ i ∈ Finset.range od, g (if h : i < od then Ops.reindex σ (fun j : Fin d => x ω j) ⟨i, h⟩
      else 0) = ∑ i : Fin od, g (x ω (σ i)) := fun ω => by
    rw [Finset.sum_range]
    simp [Ops.reindex]
  simp only [hsum]
  have hint' : ∀ i ∈ (Finset.univ : Finset (Fin od)), Integrable (fun ω => g (x ω (σ i))) μ := fun i _ =>
    hint _ (σ i).2
  have hint'' : ∀ j ∈ Finset.range d, Integrable (fun ω => g (x ω j)) μ := fun j hj =>
    hint j (Finset.mem_range.mp hj)
  refine ⟨(integrable_finsetSum _ hint').div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ hint', integral_div, integral_finsetSum _ hint'',
    Finset.sum_congr rfl fun i _ => hE _ (σ i).2, Finset.sum_congr rfl fun j hj => hE j (Finset.mem_range.mp hj)]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, Finset.card_range, nsmul_eq_mul]
  rw [mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hod.ne'), mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr hd.ne')]

/-- **`keymask`** as its visible entries (`Pre.keymaskVisible`: `Ops.reindex` onto the visible set, the input's
    entries of one common law at each `N ≥ 1`): the visible entries have the input's expected mean square and entry
    fourth moment, so the input's certificate (two-sided if the input's is) and law hold unchanged at the rule's
    exponent; the sources are the input's. -/
theorem keymask_kindSound : KindSound "keymask" (Pre.keymaskVisible (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, σ, hd, hv, hng, hexec, hκ, hlaw, hγ⟩ cs c hcs hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hval := copy_rule_val (A := A) (r := r) (Or.inr (Or.inr hkind)) hng he
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.passLaw]
  set w : ℝ → Ω → ℕ → ℝ := fun N ω i => if h : i < od N then
    Ops.reindex (σ N) (fun j : Fin (d N) => v N ω j) ⟨i, h⟩ else 0 with hw
  have hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j := fun N i hi =>
    ⟨σ N ⟨i, hi⟩, (σ N ⟨i, hi⟩).2, fun ω => by simp [hw, hi, Ops.reindex]⟩
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  have hsel : ∀ k : ℕ, Even k → VecMeas (fun _ => ‹_›) d v → ∀ N : ℝ, 1 ≤ N →
      Integrable (fun ω => (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N) μ →
      Integrable (fun ω => (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N) μ ∧
      ∫ ω, (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N ∂μ =
        ∫ ω, (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N ∂μ := fun k hk hm N hN hI => by
    obtain ⟨hod, γ, hl⟩ := hγ N hN
    exact integral_select (σ N) hod hl (g := (· ^ k)) (measurable_id.pow_const k) fun j hj =>
      integrable_entry (g := (· ^ k)) hk.pow_nonneg hI hj
        (((measurable_pi_apply (⟨j, hj⟩ : Fin (d N))).comp (hm N hN)).pow_const k).aestronglyMeasurable
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    obtain ⟨-, -, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    refine ⟨fun N hN => (hsel 2 even_two hm N hN (hi N hN)).1, hh.1, fun N hN hN0 => ?_⟩
    have heq : ems μ od w N = ems μ d v N := (hsel 2 even_two hm N hN (hi N hN)).2
    simp only [heq, hval]
    exact hh.2 N hN hN0
  · obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    refine ⟨⟨fun M hM N hN hN0 => ?_, fun T hT N hN hN0 => ?_⟩,
      n.facts_of_outMeas (outMeas_pass hent) (.cons ⟨hdp, hm⟩ .nil)⟩
    · obtain ⟨hi4, hle⟩ := hl.1 M hM N hN hN0
      obtain ⟨hI, hE⟩ := hsel 4 ⟨2, rfl⟩ hm N hN hi4
      refine ⟨hI, ?_⟩
      rw [hval]
      exact hE.trans_le hle
    · obtain ⟨ρ, hρ⟩ := hl.2 T hT N hN hN0
      choose! J hJ using hent N
      refine ⟨fun i => ρ (J i), fun i hi => ?_⟩
      obtain ⟨hj, hlj⟩ := hJ i hi
      rw [show (fun ω => w N ω i) = fun ω => v N ω (J i) from funext hlj, hval]
      exact hρ (J i) hj

/-- `Σ_{i < od} f(out_i)` of `K` copies of each entry and `P` pad entries `c`, laid out by `ix`:
    `K Σ_j f(x_j) + P f(c)`. -/
theorem sum_padCopies {od d K P : ℕ} (ix : Fin od ≃ (Fin d × Fin K) ⊕ Fin P) (x : ℕ → ℝ) (c : ℝ) (f : ℝ → ℝ) :
    ∑ i ∈ Finset.range od, f (if h : i < od then Sum.elim (fun jk => Ops.expandCopies K (fun j : Fin d => x j) jk.1
      jk.2) (fun _ => c) (ix ⟨i, h⟩) else 0) = K * ∑ j ∈ Finset.range d, f (x j) + P * f c := by
  rw [Finset.sum_range, Finset.sum_range]
  simp only [Fin.is_lt, ↓reduceDIte, Fin.eta]
  rw [Equiv.sum_comp ix fun s => f (Sum.elim (fun jk => Ops.expandCopies K (fun j : Fin d => x j) jk.1 jk.2)
    (fun _ => c) s), Fintype.sum_sum_type, Fintype.sum_prod_type]
  simp [Ops.expandCopies, Finset.mul_sum]

/-- The average over `od = d K + P` entries, a fraction `π` of them pad: `(K S + P c')/od = (1 − π) S/d + π c'`. -/
theorem padCopies_avg {od d K P : ℕ} {π S c' : ℝ} (hod : (od : ℝ) = d * K + P) (hpos : 0 < od)
    (hP : (P : ℝ) = π * od) (hS : d = 0 → S = 0) : (K * S + P * c') / od = (1 - π) * (S / d) + π * c' := by
  have ho : (od : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hpos.ne'
  rcases Nat.eq_zero_or_pos d with hd | hd
  · rw [hS hd, hP]
    field_simp
    ring
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  have hKd : (K : ℝ) = (1 - π) * od / d := by
    field_simp
    linarith
  rw [hKd, hP]
  field_simp

/-- `A N^x + B ≤ (A + B) N^e` for `x ≤ e`, `A, B ≥ 0` and `B = 0` or `e ≥ 0` (`N ≥ 1`). -/
theorem add_const_le_rpow {N A B x e : ℝ} (hN : 1 ≤ N) (hxe : x ≤ e) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hBe : B = 0 ∨ 0 ≤ e) : A * N ^ x + B ≤ (A + B) * N ^ e := by
  have h1 : A * N ^ x ≤ A * N ^ e := mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN hxe) hA
  have h2 : B ≤ B * N ^ e := by
    rcases hBe with rfl | he
    · simp
    · exact le_mul_of_one_le_right hB (Real.one_le_rpow hN he)
  linarith

/-- The lower constant of `spatialκ`: `(1 − π) lo` where the rule's exponent is the input's, or `π c²` where a
    constant is inserted and the input's exponent is nonpositive. -/
theorem spatialκ_lo {π c l : ℝ} {ins : Bool} {c0 : Cert} (h : (Pre.spatialκ π c ins [c0]).2.1 = some l) :
    (∃ l0, c0.lo = some l0 ∧ l = (1 - π) * l0 ∧ (ins = false ∨ Exp.one.le c0.exp = true)) ∨
      (l = π * c ^ 2 ∧ ins = true ∧ c0.exp.le Exp.one = true) := by
  simp only [Pre.spatialκ] at h
  split_ifs at h with h1 h2
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp h
    exact Or.inl ⟨l0, hl0, rfl, by simpa using h1⟩
  · exact Or.inr ⟨(Option.some.inj h).symm, by revert h1; cases ins <;> simp, h2⟩

/-- **`spatial_transform`** executed as constant padding (a fraction `π` of the output, value `c`) and nearest resizing
    (every entry copied `K` times): `E ms = (1 − π) E ms(x) + π c²` exactly, so the output holds the rule's exponent
    (`x`, or `max(x, 0)` when a nonzero constant is inserted) with upper constant `hi + π c²`, the lower constant
    `(1 − π) lo` where the rule's exponent is the input's and `π c²` where it is 0 (`spatialκ`); its entry fourth
    moment is at most the input's effective one plus `π c⁴`; the sources are the input's. -/
theorem spatial_kindSound (π c : ℝ) : KindSound "spatial_transform" (Pre.spatialPadCopies π c (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hkind hpre cs c' hcs hc
  obtain ⟨d, v, K, P, ix, hd, hv, hng, hexec, hκ, hlaw, hμ, hπ0, hπ1, hflag, hsz⟩ := hpre
  have := hμ
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hget := spatial_rule_get hkind hng he
  have hxe : val A r c0.exp ≤ val A r e := val_mono A r hr fun z => by
    rw [hget]
    split_ifs
    · exact le_max_left _ _
    · exact le_rfl
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  set w : ℝ → Ω → ℕ → ℝ := fun N ω i => if h : i < od N then Sum.elim (fun jk => Ops.expandCopies (K N)
    (fun j : Fin (d N) => v N ω j) jk.1 jk.2) (fun _ => c) (ix N ⟨i, h⟩) else 0 with hw
  have hcard : ∀ N, (od N : ℝ) = d N * K N + P N := fun N => by
    have h := Fintype.card_congr (ix N)
    simp only [Fintype.card_fin, Fintype.card_sum, Fintype.card_prod] at h
    exact_mod_cast h
  have havg : ∀ (k : ℕ) (N : ℝ), 1 ≤ N → ∀ ω, (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N =
      (1 - π) * ((∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N) + π * c ^ k := fun k N hN ω => by
    have hsum := sum_padCopies (ix N) (v N ω) c (· ^ k)
    simp only [hw, hsum]
    exact padCopies_avg (hcard N) (hsz N hN).1 (hsz N hN).2 fun h => by simp [h]
  have hout : OutMeas [(d, v)] od w := outMeas_one fun N m hx => measurable_pi_iff.mpr fun i => by
    simp only [hw, Fin.is_lt, ↓reduceDIte, Fin.eta]
    cases hs : ix N i with
    | inl jk => exact (measurable_pi_apply jk.1).comp hx
    | inr _ => exact measurable_const
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  have hcπ : ∀ k : ℕ, Even k → 0 ≤ π * c ^ k := fun k hk => mul_nonneg hπ0 (hk.pow_nonneg c)
  -- the affine identity `E avg_k(out) = (1 − π) E avg_k(x) + π c^k` at `N ≥ 1`, with integrability
  have hE : ∀ k : ℕ, ∀ N : ℝ, 1 ≤ N → Integrable (fun ω => (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N) μ →
      Integrable (fun ω => (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N) μ ∧
      ∫ ω, (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N ∂μ =
        (1 - π) * ∫ ω, (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N ∂μ + π * c ^ k := fun k N hN hI => by
    simp only [havg k N hN]
    refine ⟨(hI.const_mul _).add (integrable_const _), ?_⟩
    rw [integral_add (hI.const_mul _) (integrable_const _), integral_const_mul, integral_const]
    simp
  have hconst : ∀ k : ℕ, 0 < k → π * c ^ k = 0 ∨ 0 ≤ val A r e := fun k hk => by
    cases hb : n.op.op.insertsConstant
    · left
      have : ¬(c ≠ 0 ∧ π ≠ 0) := fun h => by simp [hflag.mpr h] at hb
      rcases not_and_or.mp this with h | h
      · simp [not_not.mp h, zero_pow hk.ne']
      · simp [not_not.mp h]
    · right
      simpa using val_mono A r hr (e := Exp.one) (g := e) fun z => by simp [hget, hb]
  have hB : ∀ k : ℕ, 0 < k → π * c ^ k = 0 ∨ 0 ≤ (k : ℝ) * val A r e := fun k hk =>
    (hconst k hk).imp id fun h => mul_nonneg (Nat.cast_nonneg k) h
  have hN0 : ∀ N, (Cert.of e (n.κ [c0]) (n.stated ++ c0.stated).eraseDups (n.law [c0]) (n.deps [c0])).N0 ≤ N →
      c0.N0 ≤ N := fun N h => by simpa [Cert.of, hκ, Pre.spatialκ] using h
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    have hhi := hh.hi_nonneg (ems_nonneg μ d v)
    refine ⟨fun N hN => (hE 2 N hN (hi N hN)).1, fun l hl => ?_, fun N hN hN' => ⟨?_, fun l hl => ?_⟩⟩
    · rcases spatialκ_lo (by rw [← hκ]; exact hl) with ⟨l0, hl0, rfl, -⟩ | ⟨rfl, hb, -⟩
      · exact mul_pos (by linarith) (hh.1 l0 hl0)
      · obtain ⟨hc, hπ⟩ := hflag.mp hb
        exact mul_pos (lt_of_le_of_ne hπ0 (Ne.symm hπ)) (by positivity)
    · have hq : ems μ od w N = (1 - π) * ems μ d v N + π * c ^ 2 := (hE 2 N hN (hi N hN)).2
      have hx := (hh.2 N hN (hN0 N hN')).1
      have hv0 := ems_nonneg μ d v N
      simp only [Cert.of, hκ, Pre.spatialκ]
      calc ems μ od w N = (1 - π) * ems μ d v N + π * c ^ 2 := hq
        _ ≤ c0.hi * N ^ (2 * val A r c0.exp) + π * c ^ 2 := by nlinarith
        _ ≤ (c0.hi + π * c ^ 2) * N ^ (2 * val A r e) :=
          add_const_le_rpow hN (by linarith) hhi (hcπ 2 even_two) (by simpa using hB 2 two_pos)
    · have hq : ems μ od w N = (1 - π) * ems μ d v N + π * c ^ 2 := (hE 2 N hN (hi N hN)).2
      have hv0 := ems_nonneg μ d v N
      have hc2 := hcπ 2 even_two
      rcases spatialκ_lo (by rw [← hκ]; exact hl) with ⟨l0, hl0, rfl, hcase⟩ | ⟨rfl, hb, hle1⟩
      · have hev : val A r e = val A r c0.exp := val_eq_of_get fun z => by
          rw [hget]
          rcases hcase with hb | hb
          · simp [hb]
          · have h0z : 0 ≤ get c0.exp z := by simpa using (le_true_iff _ _).mp hb z
            simp [h0z]
        have hlx := (hh.2 N hN (hN0 N hN')).2 l0 hl0
        refine le_of_le_of_eq ?_ hq.symm
        simp only [Cert.of, hev] at hlx ⊢
        nlinarith [mul_le_mul_of_nonneg_left hlx (by linarith : (0 : ℝ) ≤ 1 - π)]
      · have he0 : val A r e = 0 := by
          rw [← val_one A r]
          exact val_eq_of_get fun z => by
            have hz0 : get c0.exp z ≤ 0 := by simpa using (le_true_iff _ _).mp hle1 z
            simp [hget, hb, hz0]
        refine le_of_le_of_eq ?_ hq.symm
        simp only [Cert.of, he0, mul_zero, Real.rpow_zero, mul_one]
        nlinarith
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    have hl4 := m4e_sound hi hh hl
    obtain ⟨hdw, hmw⟩ := n.facts_of_outMeas hout (.cons ⟨hdp, hm⟩ .nil)
    refine ⟨⟨fun M' hM' N hN hN' => ?_, fun T hT => by simp [Cert.of, hlaw, Pre.spatialLaw] at hT⟩, hdw, hmw⟩
    simp only [Cert.of, hlaw, Pre.spatialLaw, Option.map_eq_some_iff] at hM'
    obtain ⟨M, hM, rfl⟩ := hM'
    obtain ⟨hi4, hle⟩ := hl4.1 M hM N hN (hN0 N hN')
    obtain ⟨hI, hq⟩ := hE 4 N hN hi4
    have h40 : 0 ≤ ∫ ω, ms4 (d N) (v N ω) ∂μ := integral_nonneg fun ω => ms4_nonneg _ _
    refine ⟨hI, hq.trans_le ?_⟩
    calc (1 - π) * ∫ ω, ms4 (d N) (v N ω) ∂μ + π * c ^ 4 ≤ M * N ^ (4 * val A r c0.exp) + π * c ^ 4 := by
          nlinarith
      _ ≤ (M + π * c ^ 4) * N ^ (4 * val A r e) :=
          add_const_le_rpow hN (by linarith) (m4_nonneg hl4 hM) (hcπ 4 ⟨2, rfl⟩) (by simpa using hB 4 (by norm_num))

/-! ### Non-vacuity -/

section witness

/-- `Pre.expandRepeat` holds with two copies of a one-entry tensor. -/
theorem expand_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "expand" ∧ Pre.expandRepeat A r asm S n μ ins od :=
  ⟨{ op := ⟨{ kind := "expand" }, [0], none, {}⟩
     exec := fun _ _ xs i => if h : i < 2 then Ops.expandCopies 2 (fun j : Fin 1 => (xs.headD fun _ => 0) j)
       ((Equiv.uniqueProd (Fin 2) (Fin 1)).symm ⟨i, h⟩).1 ((Equiv.uniqueProd (Fin 2) (Fin 1)).symm ⟨i, h⟩).2 else 0
     κ := Pre.passκ
     law := Pre.passLaw },
    ⟨[fun _ => 1], [fun _ _ _ => 0]⟩, fun _ => 2, rfl, _, _, fun _ => 2,
    fun _ => (Equiv.uniqueProd (Fin 2) (Fin 1)).symm, rfl, rfl, rfl, fun _ => two_pos, rfl, rfl, rfl⟩

/-- `Pre.ropeRows` holds with one row of two features rotated at position 1. -/
theorem rope_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "rope" ∧ Pre.ropeRows A r asm S n μ ins od :=
  ⟨{ op := ⟨{ kind := "rope" }, [0], none, {}⟩
     exec := fun _ _ xs i => if hi : i < 2 then Ops.rope 10000 1 1
       (fun f => (xs.headD fun _ => 0) ((Equiv.uniqueProd (Fin (1 + 1)) (Fin 1)).symm.symm
         (((Equiv.uniqueProd (Fin (1 + 1)) (Fin 1)).symm ⟨i, hi⟩).1, f)))
       ((Equiv.uniqueProd (Fin (1 + 1)) (Fin 1)).symm ⟨i, hi⟩).2 else 0
     κ := Pre.passκ
     law := Pre.ropeLaw },
    ⟨[fun _ => 2], [fun _ _ _ => 0]⟩, fun _ => 2, rfl, _, fun _ => 1, fun _ => 1,
    fun _ => (Equiv.uniqueProd (Fin (1 + 1)) (Fin 1)).symm, fun _ => 10000, fun _ _ => 1, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- `Pre.keymaskVisible` holds with one visible entry of two, of a common law. -/
theorem keymask_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Unit) :
    ∃ (n : Node Unit) (ins : Inputs Unit) (od : ℝ → ℕ), n.op.op.kind = "keymask" ∧
      Pre.keymaskVisible A r asm S n (Measure.dirac ()) ins od :=
  ⟨{ op := ⟨{ kind := "keymask" }, [0], none, {}⟩
     exec := fun _ _ xs i => if h : i < 1 then
       Ops.reindex (fun _ : Fin 1 => (1 : Fin 2)) (fun j : Fin 2 => (xs.headD fun _ => 0) j) ⟨i, h⟩ else 0
     κ := Pre.passκ
     law := Pre.passLaw },
    ⟨[fun _ => 2], [fun _ _ _ => 0]⟩, fun _ => 1, rfl, _, _, fun _ _ => 1, rfl, rfl, rfl, rfl, rfl, rfl,
    fun _ _ => ⟨one_pos, Measure.dirac 0, fun _ _ => ⟨aemeasurable_const, by simp⟩⟩⟩

/-- `Pre.zeroTensor` holds. -/
theorem zero_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "zero" ∧ Pre.zeroTensor A r asm S n μ ins od :=
  ⟨{ op := ⟨{ kind := "zero" }, [0], none, {}⟩, exec := fun _ _ _ _ => 0, κ := Pre.zeroκ, law := Pre.zeroLaw },
    ⟨[fun _ => 1], [fun _ _ _ => 1]⟩, fun _ => 1, rfl, _, _, rfl, rfl, rfl, rfl, rfl⟩

/-- `Pre.linearZero` holds: a linear op of a zero-initialised parameter. -/
theorem linearZero_pre_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Ω) (μ : Measure Ω) :
    ∃ (n : Node Ω) (ins : Inputs Ω) (od : ℝ → ℕ), n.op.op.kind = "linear" ∧ Pre.linearZero A r asm S n μ ins od :=
  ⟨{ op := ⟨{ kind := "linear", paramName := some "W" }, [0], some ⟨none, some Exp.one, none⟩, {}⟩
     exec := Pre.linearExec (fun _ => 1) (fun _ => 1) (fun _ => 1) fun _ _ _ _ => 0
     κ := Pre.zeroκ
     law := Pre.zeroLaw },
    ⟨[fun _ => 1], [fun _ _ _ => 1]⟩, fun _ => 1, rfl, _, _, _, _, _, _, rfl, rfl, rfl, rfl, fun _ _ _ _ => rfl,
    rfl, rfl⟩

/-- The witness `bias` node: a zero-initialised bias whose grown part is O(1). -/
noncomputable def biasZeroWitness : Node Unit :=
  { op := ⟨{ kind := "bias", paramName := some "b" }, [0], some ⟨none, some Exp.one, some Exp.one⟩, {}⟩
    exec := fun _ _ xs j => Ops.biasAdd ((xs.headD fun _ => 0) j) 0
    κ := Pre.biasZeroκ Exp.one
    law := Pre.passLaw }

/-- **`Pre.biasZero` is satisfiable with the two-sided branch firing**: on an input of exponent width¹ ≥ grown = O(1),
    two-sided, the certificate is two-sided at the input's lower constant and exponent value 1. -/
theorem biasZero_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Unit) (μ : Measure Unit) :
    Pre.biasZero A r asm S biasZeroWitness μ ⟨[fun _ => 1], [fun _ _ _ => 1]⟩ (fun _ => 1) ∧
      ∃ c, biasZeroWitness.certify [⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩] = some c ∧ c.lo = some 1 ∧
        val {"width"} (fun _ => 1) c.exp = 1 := by
  refine ⟨⟨_, _, _, fun _ _ _ => 0, rfl, rfl, rfl, rfl, fun _ _ _ => rfl, rfl, rfl⟩, ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (biasZeroWitness.rule.rule [[("width", 1)]]).isSome = true by decide)
  have hle : Exp.le Exp.one [("width", 1)] = true := by decide
  have hget := biasZero_rule_get (Or.inl rfl) rfl hrule
  have hf : biasZeroWitness.fresh [⟨[("width", 1)], 1, some 1, 1, [], {}, some []⟩] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_, ?_⟩
  · simp [Cert.of, biasZeroWitness, Pre.biasZeroκ, hle]
  · simp only [Cert.of]
    rw [val_eq_of_get (e := m) (x := [("width", 1)]) fun z => by rw [hget, max_eq_left ((le_true_iff _ _).mp hle z)]]
    simp [val, Exp.get]

/-- The witness layout: entry 0 the kept input entry, entry 1 the pad entry. -/
def spatialWitnessIx : Fin 2 ≃ (Fin 1 × Fin 1) ⊕ Fin 1 :=
  (finSumFinEquiv (m := 1) (n := 1)).symm.trans (Equiv.sumCongr (Equiv.uniqueProd (Fin 1) (Fin 1)).symm (Equiv.refl _))

/-- The witness `spatial_transform` node: one entry kept, one pad entry of value 1 (`π = 1/2`, a constant inserted). -/
noncomputable def spatialWitness : Node Unit :=
  { op := ⟨{ kind := "spatial_transform", insertsConstant := true }, [0], none, {}⟩
    exec := fun _ _ xs i => if h : i < 2 then Sum.elim (fun jk => Ops.expandCopies 1
      (fun j : Fin 1 => (xs.headD fun _ => 0) j) jk.1 jk.2) (fun _ => 1) (spatialWitnessIx ⟨i, h⟩) else 0
    κ := Pre.spatialκ (1 / 2) 1 true
    law := Pre.spatialLaw (1 / 2) 1 }

/-- **`Pre.spatialPadCopies` is satisfiable with the pad branch firing**: on an input of exponent width⁻¹ (below the
    inserted constant), the rule's exponent is O(1) and the certificate two-sided with lower constant `π c² = 1/2`. -/
theorem spatial_witness (A : Finset String) (r : String → ℝ) (asm : String → Prop)
    (S : String → ℝ → MeasurableSpace Unit) :
    Pre.spatialPadCopies (1 / 2) 1 A r asm S spatialWitness (Measure.dirac ()) ⟨[fun _ => 1], [fun _ _ _ => 1]⟩
        (fun _ => 2) ∧
      ∃ c, spatialWitness.certify [⟨[("width", -1)], 1, some 1, 1, [], {}, some []⟩] = some c ∧
        c.lo = some (1 / 2) := by
  refine ⟨⟨_, _, fun _ => 1, fun _ => 1, fun _ => spatialWitnessIx, rfl, rfl, rfl, rfl, rfl, rfl,
    inferInstance, by norm_num, by norm_num, ⟨fun _ => by norm_num, fun _ => rfl⟩, fun _ _ => ⟨two_pos, by norm_num⟩⟩,
    ?_⟩
  obtain ⟨m, hrule⟩ := Option.isSome_iff_exists.mp
    (show (spatialWitness.rule.rule [[("width", -1)]]).isSome = true by decide)
  have h1 : Exp.le Exp.one [("width", -1)] = false := by decide
  have h2 : Exp.le [("width", -1)] Exp.one = true := by decide
  have hf : spatialWitness.fresh [⟨[("width", -1)], 1, some 1, 1, [], {}, some []⟩] = true := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte, List.map_cons, List.map_nil]; rw [hrule]; rfl, ?_⟩
  simp [Cert.of, spatialWitness, Pre.spatialκ, h1, h2]

end witness

end TensorEngine.AbsInt
