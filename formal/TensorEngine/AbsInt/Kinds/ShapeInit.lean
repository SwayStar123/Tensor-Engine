/- Local soundness at init under `Pre/ShapeInit.lean` of the exact, restricted and zero-valued transfers: the
   rule's exponent and the executed op's moments (the copies of `expand`, the rotation of `rope`
   (`rope_rotation_identity_holds`), the visible scores of `keymask`, the gather of `spatial_transform`), or an
   output that is exactly zero. Witnesses in `Kinds/ShapeInitWitness.lean`. -/
import TensorEngine.AbsInt.Deterministic
import TensorEngine.AbsInt.Moments
import TensorEngine.AbsInt.Obligation
import TensorEngine.AbsInt.Pre.ShapeInit
import TensorEngine.AbsInt.Terms
import TensorEngine.Proofs.Attention
import TensorEngine.Proofs.RuleCheck.Forward2Basic

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ}

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx} {x e : Exp}

/-- The rule's output exponent for `expand`, `rope` and `keymask` without a hidden diagonal (claims EXPAND_FORWARD,
    ROPE_ROTATION, KEYMASK_RESTRICTION, each `x`): the input's. -/
theorem copy_rule_val (hk : op.kind = "expand" ∨ op.kind = "rope" ∨ op.kind = "keymask")
    (hh : op.kind = "keymask" → op.hiddenDiagonal = none)
    (hng : pretrainedShape p = false) (h : (forwardNode op inputs p ctx).rule [x] = some e) :
    val A r e = val A r x := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  rcases hk with hk | hk | hk <;>
    simp [forwardPrim, hk, hh, nth, need, Claim.exponent, Claim.termValue, Claims.EXPAND_FORWARD,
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

/-- **`zero`** executed as the zero tensor: whatever the rule's exponent, the output is within upper constant 0. -/
theorem zero_kindSound : KindSound "zero" (Pre.zeroTensor (Ω := Ω)) := by
  intro A r _ asm S n μ ins od _ ⟨d, v, hd, hv, hexec, hκ, hlaw⟩ cs c hcs _ hc
  obtain ⟨c0, e, -, -, -, rfl⟩ := certify_one hd hv hcs hc
  exact concF_zero (fun N ω i => by simp [hexec]) (by simp [Cert.of, hκ, Pre.zeroκ])
    (by simp [Cert.of, hκ, Pre.zeroκ]) (by simp [Cert.of, hlaw, Pre.zeroLaw])

/-- **A zero-initialised `linear`** (`σ` absent, weights `≡ 0`): the executed `Ops.linear` output is zero, so
    whatever the rule's exponent (its zero-init branch reads the grown part), it is within upper constant 0. -/
theorem linearZero_kindSound : KindSound "linear" (Pre.linearZero (Ω := Ω)) := by
  intro A r _ asm S n μ ins od _ ⟨d, v, mu, g, kf, W, hd, hv, _, hexec, hW, hκ, hlaw⟩ cs c hcs _ hc
  obtain ⟨c0, e, -, -, -, rfl⟩ := certify_one hd hv hcs hc
  exact concF_zero (fun N ω i => by simp [hexec, Pre.linearExec, hW])
    (by simp [Cert.of, hκ, Pre.zeroκ]) (by simp [Cert.of, hκ, Pre.zeroκ]) (by simp [Cert.of, hlaw, Pre.zeroLaw])

/-- **A zero-initialised `bias` / `score_bias`** (`σ` absent, grown part `g`, bias entries `≡ 0`): the executed
    `Ops.biasAdd` returns the input, so its certificate holds at the rule's exponent `max(x, g) ≥ x` with the same
    constants, two-sided when `g ≤ x` componentwise (the max is then `x`), and its law and sources carry over. -/
theorem biasZero_kindSound (k : String) (hk : k = "bias" ∨ k = "score_bias") :
    KindSound k (Pre.biasZero (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hkind ⟨v, mu, g, B, hd, hv, hp, hexec, hB, hκ, hlaw⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hget := biasZero_rule_get (hkind ▸ hk) hp he
  have hle : val A r c0.exp ≤ val A r e := val_mono A r hr fun z => by rw [hget]; exact le_max_left _ _
  have heq : g.le c0.exp = true → val A r e = val A r c0.exp := fun h =>
    val_congr fun z => by rw [hget, max_eq_left ((le_true_iff _ _).mp h z)]
  have hw : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = v := by
    funext N ω j
    simp [hv, hexec, hB, Ops.biasAdd]
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  rw [hw]
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    refine ⟨fun N hN hN0 => hi N hN (by simpa only [Cert.of, hκ, Pre.biasZeroκ] using hN0),
      holds_raise hh (ems_nonneg μ od v) hle (by simp [Cert.of, hκ, Pre.biasZeroκ])
      (by simp [Cert.of, hκ, Pre.biasZeroκ]) fun l hl => ?_⟩
    simp only [Cert.of, hκ, Pre.biasZeroκ] at hl
    split_ifs at hl with hg
    exact ⟨hl, heq hg⟩
  · obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    exact ⟨by simpa [Cert.of, hκ, hlaw, Pre.biasZeroκ, Pre.passLaw] using (lawHolds_raise hl hle).noRows,
      n.facts_of_outMeas (outMeas_pass fun N i hi => ⟨i, hi, fun _ => rfl⟩) (.cons ⟨hdp, hm⟩ .nil)⟩

/-- The `K` copies of `d` entries laid out by `ix` (feature × copy): a sum of `F` of their features is `K` times the
    entries'. -/
theorem sum_expandCopies {od d K : ℕ} (ix : Fin od ≃ Fin d × Fin K) (F : ℕ → ℝ) :
    ∑ i, F (ix i).1 = K * ∑ j ∈ Finset.range d, F j := by
  rw [Equiv.sum_comp ix (fun jk => F jk.1), Fintype.sum_prod_type, Finset.sum_range]
  simp [Finset.mul_sum]

/-- The copies' size: `od = d K`. -/
theorem card_expandCopies {od d K : ℕ} (ix : Fin od ≃ Fin d × Fin K) : (od : ℝ) = d * K := by
  have h := Fintype.card_congr ix
  simp only [Fintype.card_fin, Fintype.card_prod] at h
  exact_mod_cast h

/-- **`expand`** executed as the copies of `Ops.expandCopies` (every entry `K ≥ 1` times, any layout): the mean square
    and entry fourth moment are kept exactly and the entries are input entries, so the input's certificate (two-sided
    if the input's is) and law hold unchanged at the rule's exponent. -/
theorem expand_kindSound : KindSound "expand" (Pre.expandRepeat (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, K, ix, hd, hv, hng, hK, hexec, hκ, hlaw⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hval := copy_rule_val (A := A) (r := r) (Or.inl hkind) (by simp [hkind]) hng he
  have hpow : ∀ (k : ℕ) N ω, (∑ i ∈ Finset.range (od N), (if h : i < od N then Ops.expandCopies (K N)
      (fun j : Fin (d N) => v N ω j) (ix N ⟨i, h⟩).1 (ix N ⟨i, h⟩).2 else 0) ^ k) / od N =
      (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N := fun k N ω => by
    rw [Finset.sum_range]
    simp only [Fin.is_lt, ↓reduceDIte, Fin.eta, Ops.expandCopies]
    rw [sum_expandCopies (ix N) (v N ω · ^ k), card_expandCopies (ix N), mul_comm (d N : ℝ)]
    exact mul_div_mul_left _ _ (Nat.cast_ne_zero.mpr (hK N).ne')
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.passLaw]
  exact ⟨conc_pass h0.1 (fun N ω => hpow 2 N ω) hval rfl rfl rfl (stated_sub (List.Subset.refl _)),
    facts_pass h0.2 (fun N ω => hpow 4 N ω) (fun N i hi => ⟨(ix N ⟨i, hi⟩).1, (ix N ⟨i, hi⟩).1.2,
      fun ω => by simp [hi, Ops.expandCopies]⟩) hval le_rfl rfl (stated_sub (List.Subset.refl _)) rfl⟩

/-- `Ops.ropeFreq` is continuous in its input, entry by entry. -/
theorem continuous_rope {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ) (f : Fin (h + h)) :
    Continuous fun x : Fin (h + h) → ℝ => Ops.ropeFreq freq scale inverse t x f := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) f
  · simp only [Ops.ropeFreq_left]
    fun_prop
  · simp only [Ops.ropeFreq_right]
    fun_prop

/-- A rotation of a pair at most doubles its entry fourth moment: `u⁴ + w⁴ ≤ (u² + w²)² = (a² + b²)² ≤
    2 (a⁴ + b⁴)`. -/
theorem rot_pow_four_le (a b c s : ℝ) (h : c ^ 2 + s ^ 2 = 1) :
    (a * c - b * s) ^ 4 + (a * s + b * c) ^ 4 ≤ 2 * (a ^ 4 + b ^ 4) := by
  have huw : (a * c - b * s) ^ 2 + (a * s + b * c) ^ 2 = a ^ 2 + b ^ 2 := by linear_combination (a ^ 2 + b ^ 2) * h
  nlinarith [sq_nonneg ((a * c - b * s) * (a * s + b * c)), sq_nonneg (a ^ 2 - b ^ 2)]

/-- RoPE on one row at most doubles `Σ x⁴`. -/
theorem rope_sum_four_le {h : ℕ} (freq : Fin h → ℝ) (scale : ℝ) (inverse : Bool) (t : ℕ)
    (x : Fin (h + h) → ℝ) : ∑ f, Ops.ropeFreq freq scale inverse t x f ^ 4 ≤ 2 * ∑ f, x f ^ 4 := by
  rw [Fin.sum_univ_add, Fin.sum_univ_add, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by
    rw [Ops.ropeFreq_left, Ops.ropeFreq_right]
    exact rot_pow_four_le _ _ _ _ (Real.cos_sq_add_sin_sq _)

/-- A sum over the `od` entries laid out by `ix` as rows × features, row by row. -/
theorem sum_rows {od P h : ℕ} (ix : Fin od ≃ Fin P × Fin (h + h)) (F : Fin P × Fin (h + h) → ℝ) :
    ∑ i ∈ Finset.range od, (if hi : i < od then F (ix ⟨i, hi⟩) else 0) = ∑ p, ∑ f, F (p, f) := by
  rw [Finset.sum_range]
  simp only [Fin.is_lt, ↓reduceDIte, Fin.eta]
  rw [Equiv.sum_comp ix F, Fintype.sum_prod_type]

/-- The executed RoPE of the rows of `x` (laid out by `ix`, row `p` at position `t p`): its sum of squares is `x`'s
    and its sum of fourth powers at most twice `x`'s. -/
theorem rope_sums {od P h : ℕ} (ix : Fin od ≃ Fin P × Fin (h + h)) (freq : Fin h → ℝ) (scale : ℝ)
    (inverse : Bool) (t : Fin P → ℕ) (x : ℕ → ℝ) :
    let y : ℕ → ℝ := fun i => if hi : i < od then Ops.ropeFreq freq scale inverse (t (ix ⟨i, hi⟩).1)
      (fun f => x (ix.symm ((ix ⟨i, hi⟩).1, f))) (ix ⟨i, hi⟩).2 else 0
    ∑ i ∈ Finset.range od, y i ^ 2 = ∑ i ∈ Finset.range od, x i ^ 2 ∧
      ∑ i ∈ Finset.range od, y i ^ 4 ≤ 2 * ∑ i ∈ Finset.range od, x i ^ 4 := by
  intro y
  have hx : ∀ k : ℕ, ∑ i ∈ Finset.range od, x i ^ k = ∑ p, ∑ f, x (ix.symm (p, f)) ^ k := fun k => by
    rw [Finset.sum_range, ← Equiv.sum_comp ix.symm, Fintype.sum_prod_type]
  have hy : ∀ k : ℕ, ∑ i ∈ Finset.range od, y i ^ k =
      ∑ p, ∑ f, Ops.ropeFreq freq scale inverse (t p) (fun g => x (ix.symm (p, g))) f ^ k := fun k => by
    rw [← sum_rows ix fun pf => Ops.ropeFreq freq scale inverse (t pf.1) (fun g => x (ix.symm (pf.1, g))) pf.2 ^ k]
    refine Finset.sum_congr rfl fun i hi => ?_
    simp only [y, Finset.mem_range.mp hi, ↓reduceDIte]
  refine ⟨by rw [hx, hy]; exact Finset.sum_congr rfl fun p _ =>
    (rope_rotation_identity_holds h freq scale inverse (t p) (fun g => x (ix.symm (p, g))) 0).1, ?_⟩
  rw [hx, hy, Finset.mul_sum]
  exact Finset.sum_le_sum fun p _ => rope_sum_four_le _ _ _ _ _

/-- **`rope`** executed as `Ops.ropeFreq` on each row (at its own position, any frequencies, position scale and
    direction): a rotation of each feature pair keeps every row's sum of squares, so the mean square is kept exactly
    and the input's certificate (two-sided if the input's is) holds unchanged at the rule's exponent; the entry fourth
    moment at most doubles (`ropeLaw`); the sources are the input's. -/
theorem rope_kindSound : KindSound "rope" (Pre.ropeRows (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨v, P, h, ix, freq, scale, inverse, t, hd, hv, hng, hexec, hκ, hlaw⟩ cs c hcs _
    hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hval := copy_rule_val (A := A) (r := r) (Or.inr (Or.inl hkind)) (by simp [hkind]) hng he
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  set w : ℝ → Ω → ℕ → ℝ := fun N ω i =>
      if hi : i < od N then Ops.ropeFreq (freq N) (scale N) (inverse N) (t N (ix N ⟨i, hi⟩).1)
    (fun f => v N ω ((ix N).symm ((ix N ⟨i, hi⟩).1, f))) (ix N ⟨i, hi⟩).2 else 0 with hw
  have hsums := fun N ω => rope_sums (ix N) (freq N) (scale N) (inverse N) (t N) (v N ω)
  have hms : ∀ N ω, ms (od N) (w N ω) = ms (od N) (v N ω) := fun N ω => by
    rw [ms, ms, (hsums N ω).1]
  have h4 : ∀ N ω, ms4 (od N) (w N ω) ≤ 2 * ms4 (od N) (v N ω) := fun N ω => by
    rw [ms4, ms4, mul_div_assoc']
    exact div_le_div_of_nonneg_right (hsums N ω).2 (Nat.cast_nonneg _)
  have hout : OutMeas [(od, v)] od w := outMeas_one fun N m hx => measurable_pi_iff.mpr fun i => by
    simp only [hw, Fin.is_lt, ↓reduceDIte, Fin.eta]
    exact ((continuous_rope (freq N) (scale N) (inverse N) (t N (ix N i).1) (ix N i).2).comp
      (continuous_pi fun g => continuous_apply ((ix N).symm ((ix N i).1, g)))).measurable.comp hx
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  simp only [Cert.of, hκ, hlaw, Pre.passκ, Pre.ropeLaw]
  refine ⟨conc_pass h0.1 hms hval rfl rfl rfl hst, fun hasm => ?_⟩
  obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
  obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
  have hl4 := m4e_sound hi hh hl
  obtain ⟨hdw, hmw⟩ := n.facts_of_outMeas hout (.cons ⟨hdp, hm⟩ .nil)
  refine ⟨⟨fun M' hM' N hN hN0 => ?_, fun T hT => by simp at hT, fun _ h => by simp at h⟩, hdw, hmw⟩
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


/-- The entries an injection reads sum to at most all the entries (nonnegative terms). -/
theorem sum_inj_le {m d : ℕ} (ι : Fin m → Fin d) (hι : Function.Injective ι) (w : Fin d → ℝ)
    (hw : ∀ j, 0 ≤ w j) : ∑ i, w (ι i) ≤ ∑ j, w j := by
  rw [← Finset.sum_image fun a _ b _ h => hι h]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun j _ _ => hw j

/-- The average over the `m > 0` entries an injection reads, `d ≤ a m`: at most `a` times the average over all `d`
    (nonnegative terms). -/
theorem avg_inj_le {m d : ℕ} (σ : Fin m → Fin d) (hσ : Function.Injective σ) {a : ℝ} (hm : 0 < m)
    (had : (d : ℝ) ≤ a * m) (g : ℕ → ℝ) (hg : ∀ j, 0 ≤ g j) :
    (∑ i, g (σ i)) / m ≤ a * ((∑ j ∈ Finset.range d, g j) / d) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hd' : (0 : ℝ) < d := Nat.cast_pos.mpr (Fin.pos (σ ⟨0, hm⟩))
  have hS : ∑ i, g (σ i) ≤ ∑ j ∈ Finset.range d, g j := by
    rw [Finset.sum_range]
    exact sum_inj_le σ hσ (fun j => g j) fun j => hg j
  have hS0 : 0 ≤ ∑ j ∈ Finset.range d, g j := Finset.sum_nonneg fun j _ => hg j
  calc (∑ i, g (σ i)) / m ≤ (∑ j ∈ Finset.range d, g j) / m := div_le_div_of_nonneg_right hS hm'.le
    _ = d / m * ((∑ j ∈ Finset.range d, g j) / d) := by field_simp
    _ ≤ a * ((∑ j ∈ Finset.range d, g j) / d) :=
        mul_le_mul_of_nonneg_right ((div_le_iff₀ hm').mpr had) (div_nonneg hS0 hd'.le)

/-- **`keymask`** as its visible scores (`Pre.keymaskVisible`: `Ops.reindex` by an injection onto `od ≥ d / a` visible
    entries): every even power's average over the visible entries is at most `a` times the input's, pointwise, so the
    output holds the rule's exponent upper only, `a hi_x`, with entry fourth moment `a M` and the input's Gaussian
    mixture (entrywise); the sources are the input's. -/
theorem keymask_kindSound (a : ℝ) : KindSound "keymask" (Pre.keymaskVisible a (Ω := Ω)) := by
  intro A r _ asm S n μ ins od hkind ⟨d, v, σ, hd, hv, hng, hhid, hσ, hsz, hexec, hκ, hlaw⟩ cs c hcs _ hc
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hval := copy_rule_val (A := A) (r := r) (Or.inr (Or.inr hkind)) (fun _ => hhid) hng he
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  simp only [Cert.of, hκ, hlaw, Pre.keymaskκ, Pre.keymaskLaw]
  set w : ℝ → Ω → ℕ → ℝ := fun N ω i => if h : i < od N then
    Ops.reindex (σ N) (fun j : Fin (d N) => v N ω j) ⟨i, h⟩ else 0 with hw
  have hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j := fun N i hi =>
    ⟨σ N ⟨i, hi⟩, (σ N ⟨i, hi⟩).2, fun ω => by simp [hw, hi, Ops.reindex]⟩
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  have ha : 0 ≤ a := by
    obtain ⟨h1, h2⟩ := hsz 1 le_rfl
    exact nonneg_of_mul_nonneg_left ((Nat.cast_nonneg _).trans h2) (Nat.cast_pos.mpr h1)
  have hle : ∀ k : ℕ, Even k → ∀ N : ℝ, 1 ≤ N →
      ∀ ω, (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N ≤
      a * ((∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N) := fun k hk N hN ω => by
    obtain ⟨hod, had⟩ := hsz N hN
    rw [Finset.sum_range]
    simp only [hw, Fin.is_lt, ↓reduceDIte, Fin.eta, Ops.reindex]
    exact avg_inj_le (σ N) (hσ N) hod had (fun j => v N ω j ^ k) fun j => hk.pow_nonneg _
  have hdom : ∀ {f g : Ω → ℝ}, Integrable g μ → AEStronglyMeasurable f μ → (∀ ω, 0 ≤ f ω) →
      (∀ ω, f ω ≤ a * g ω) →
      Integrable f μ ∧ ∫ ω, f ω ∂μ ≤ a * ∫ ω, g ω ∂μ := fun hg hf h0 hle' =>
    have hI := (hg.const_mul a).mono' hf (Filter.Eventually.of_forall fun ω => by
      rw [Real.norm_of_nonneg (h0 ω)]
      exact hle' ω)
    ⟨hI, (integral_mono hI (hg.const_mul a) hle').trans_eq (integral_const_mul _ _)⟩
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    obtain ⟨-, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    obtain ⟨-, hmw⟩ := n.facts_of_outMeas (outMeas_pass hent) (.cons ⟨hdp, hm⟩ .nil)
    have hE := fun N hN hN0 => hdom (hi N hN hN0) (measurable_ms (hmw N hN)).aestronglyMeasurable
      (fun ω => ms_nonneg _ _) (hle 2 even_two N hN)
    refine ⟨fun N hN hN0 => (hE N hN hN0).1, fun l hl => by simp at hl, fun N hN hN0 => ⟨?_, fun l hl => by
      simp at hl⟩⟩
    rw [hval, mul_assoc]
    exact (hE N hN hN0).2.trans (mul_le_mul_of_nonneg_left (hh.2 N hN hN0).1 ha)
  · obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    obtain ⟨hdw, hmw⟩ := n.facts_of_outMeas (outMeas_pass hent) (.cons ⟨hdp, hm⟩ .nil)
    refine ⟨⟨fun M' hM' N hN hN0 => ?_, fun T hT N hN hN0 => ?_, fun _ h => by simp at h⟩, hdw, hmw⟩
    · obtain ⟨M, hM, rfl⟩ := Option.map_eq_some_iff.mp hM'
      obtain ⟨hi4, hle4⟩ := hl.1 M hM N hN hN0
      obtain ⟨hI, hE⟩ := hdom hi4 (measurable_ms4 (hmw N hN)).aestronglyMeasurable (fun ω => ms4_nonneg _ _)
        (hle 4 ⟨2, rfl⟩ N hN)
      refine ⟨hI, hE.trans ?_⟩
      rw [hval, mul_assoc]
      exact mul_le_mul_of_nonneg_left hle4 ha
    · obtain ⟨ρ, hρ⟩ := hl.2.1 T hT N hN hN0
      choose! J hJ using hent N
      refine ⟨fun i => ρ (J i), fun i hi => ?_⟩
      obtain ⟨hj, hlj⟩ := hJ i hi
      rw [show (fun ω => w N ω i) = fun ω => v N ω (J i) from funext hlj, hval]
      exact hρ (J i) hj

/-- A gather `σ` of `d` entries and one more (the pad slot), each of the `d` read `K` times: a sum over the gather is
    `K` times the `d` entries' plus the pad slot's times its count. -/
theorem sum_gather {od d K : ℕ} (σ : Fin od → Fin (d + 1))
    (hK : ∀ j : Fin d, (Finset.univ.filter fun i => σ i = Fin.castAdd 1 j).card = K) (w : Fin (d + 1) → ℝ) :
    ∑ i, w (σ i) = K * ∑ j : Fin d, w (Fin.castAdd 1 j) +
      (Finset.univ.filter fun i => σ i = Fin.natAdd d 0).card * w (Fin.natAdd d 0) := by
  rw [← Finset.sum_fiberwise' Finset.univ σ w, Fin.sum_univ_add]
  simp [Finset.sum_const, hK, Finset.mul_sum]

/-- The gather's size: `K d` copies and the pad entries. -/
theorem card_gather {od d K : ℕ} (σ : Fin od → Fin (d + 1))
    (hK : ∀ j : Fin d, (Finset.univ.filter fun i => σ i = Fin.castAdd 1 j).card = K) :
    od = K * d + (Finset.univ.filter fun i => σ i = Fin.natAdd d 0).card := by
  have h := Finset.card_eq_sum_card_fiberwise (s := Finset.univ) (t := Finset.univ) (f := σ)
    fun _ _ => Finset.mem_univ _
  rw [Finset.card_univ, Fintype.card_fin, Fin.sum_univ_add] at h
  simpa [hK, mul_comm] using h

/-- The average over `od = K d + P` entries, `K S` from the copies and `P c'` from the pad: `q (S/d) + (1 − q) c'`
    with `q = K d / od` the copies' fraction. -/
theorem gather_avg {od d K P : ℕ} {S c' : ℝ} (hod : od = K * d + P) (hpos : 0 < od) (hS : d = 0 → S = 0) :
    (K * S + P * c') / od = (K * d / od : ℝ) * (S / d) + (1 - K * d / od) * c' := by
  have ho : (od : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hpos.ne'
  have hP : (P : ℝ) = od - K * d := by
    rw [hod]
    push_cast
    ring
  rcases Nat.eq_zero_or_pos d with hd | hd
  · subst hd
    rw [hS rfl, hP]
    simp [ho]
  · have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
    rw [hP]
    field_simp

/-- The lower constant of `spatialκ`: `(1 − πhi) lo` where the rule's exponent is the input's, or `πlo c²` where a
    constant is inserted and the input's exponent is nonpositive. -/
theorem spatialκ_lo {πlo πhi c l : ℝ} {ins : Bool} {c0 : Cert}
    (h : (Pre.spatialκ πlo πhi c ins [c0]).2.1 = some l) :
    (∃ l0, c0.lo = some l0 ∧ l = (1 - πhi) * l0 ∧ (ins = false ∨ Exp.one.le c0.exp = true)) ∨
      (l = πlo * c ^ 2 ∧ ins = true ∧ c0.exp.le Exp.one = true) := by
  simp only [Pre.spatialκ] at h
  split_ifs at h with h1 h2
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp h
    exact Or.inl ⟨l0, hl0, rfl, by simpa using h1⟩
  · exact Or.inr ⟨(Option.some.inj h).symm, by revert h1; cases ins <;> simp, h2⟩

/-- **`spatial_transform`** executed as constant padding and nearest resizing (`Ops.reindex` of the input with the pad
    constant `c` appended, every entry read `K` times, the copies a fraction `q = K d / od ∈ [1 − πhi, 1 −
    πlo]`): `E avg_k = q E avg_k(x) + (1 − q) c^k` exactly, so the output holds the rule's exponent (`x`, or
    `max(x, 0)` when a nonzero constant is inserted) with upper constant `hi + πhi c²`, the lower constant
    `(1 − πhi) lo` where the rule's exponent is the input's and `πlo c²` where it is 0 (`spatialκ`); its entry
    fourth moment is at most the input's effective one plus `πhi c⁴`; the sources are the input's. -/
theorem spatial_kindSound (πlo πhi c : ℝ) :
    KindSound "spatial_transform" (Pre.spatialPad πlo πhi c (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hkind hpre cs c' hcs _ hc
  obtain ⟨d, v, σ, K, hd, hv, hng, hK, hexec, hκ, hlaw, hμ, hlo0, hlohi, hhi1, hins, hnins, hsz⟩ := hpre
  have := hμ
  obtain ⟨c0, e, h0, he, -, rfl⟩ := certify_one hd hv hcs hc
  have hget := spatial_rule_get hkind hng he
  have hxe : val A r c0.exp ≤ val A r e := val_mono A r hr fun z => by
    rw [hget]
    split_ifs
    · exact le_max_left _ _
    · exact le_rfl
  simp only [hv, hexec, List.map_cons, List.map_nil, List.headD_cons]
  set w : ℝ → Ω → ℕ → ℝ := fun N ω i => if h : i < od N then Ops.reindex (σ N)
    (Ops.concat2 (fun t : Fin (d N) => v N ω t) fun _ : Fin 1 => c) ⟨i, h⟩ else 0 with hw
  set q : ℝ → ℝ := fun N => (K N * d N / od N : ℝ) with hq
  have hqb : ∀ N : ℝ, 1 ≤ N → 1 - πhi ≤ q N ∧ q N ≤ 1 - πlo := fun N hN => by
    obtain ⟨hod, h1, h2⟩ := hsz N hN
    have hp : (0 : ℝ) < od N := Nat.cast_pos.mpr hod
    exact ⟨(le_div_iff₀ hp).mpr h1, (div_le_iff₀ hp).mpr h2⟩
  have havg : ∀ k : ℕ, 0 < k → ∀ N : ℝ, 1 ≤ N →
      ∀ ω, (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N =
      q N * ((∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N) + (1 - q N) * c ^ k := fun k hk N hN ω => by
    have hsum := sum_gather (σ N) (hK N)
      fun y => Ops.concat2 (fun t : Fin (d N) => v N ω t) (fun _ : Fin 1 => c) y ^ k
    simp only [Ops.concat2, Fin.addCases_left, Fin.addCases_right] at hsum
    rw [Finset.sum_range]
    simp only [hw, Fin.is_lt, ↓reduceDIte, Fin.eta, Ops.reindex, Ops.concat2]
    rw [hsum, ← Finset.sum_range fun j => v N ω j ^ k]
    exact gather_avg (card_gather (σ N) (hK N)) (hsz N hN).1 fun h => by simp [h]
  have hout : OutMeas [(d, v)] od w := outMeas_one fun N m hx => measurable_pi_iff.mpr fun i => by
    simp only [hw, Fin.is_lt, ↓reduceDIte, Fin.eta, Ops.reindex]
    generalize σ N i = y
    induction y using Fin.addCases with
    | left j =>
      simp only [Ops.concat2, Fin.addCases_left]
      exact (measurable_pi_apply j).comp hx
    | right _ => simp [Ops.concat2]
  have hst : ∀ s ∈ c0.stated, s ∈ (n.stated ++ c0.stated).eraseDups := stated_sub (List.Subset.refl _)
  have hπhi : 0 ≤ πhi := hlo0.trans hlohi
  have hE : ∀ k : ℕ, 0 < k → ∀ N : ℝ, 1 ≤ N →
      Integrable (fun ω => (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N) μ →
      Integrable (fun ω => (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N) μ ∧
      ∫ ω, (∑ i ∈ Finset.range (od N), w N ω i ^ k) / od N ∂μ =
        q N * ∫ ω, (∑ j ∈ Finset.range (d N), v N ω j ^ k) / d N ∂μ + (1 - q N) * c ^ k :=
            fun k hk N hN hI => by
    simp only [havg k hk N hN]
    refine ⟨(hI.const_mul _).add (integrable_const _), ?_⟩
    rw [integral_add (hI.const_mul _) (integrable_const _), integral_const_mul, integral_const]
    simp
  have hconst : ∀ k : ℕ, 0 < k → πhi * c ^ k = 0 ∨ 0 ≤ val A r e := fun k hk => by
    cases hb : n.op.op.insertsConstant
    · left
      rcases hnins hb with h | h
      · simp [h, zero_pow hk.ne']
      · simp [h]
    · right
      simpa using val_mono A r hr (e := Exp.one) (g := e) fun z => by simp [hget, hb]
  have hB : ∀ k : ℕ, 0 < k → πhi * c ^ k = 0 ∨ 0 ≤ (k : ℝ) * val A r e := fun k hk =>
    (hconst k hk).imp id fun h => mul_nonneg (Nat.cast_nonneg k) h
  have hN0 : ∀ N, (Cert.of e (n.κ [c0]) (n.stated ++ c0.stated).eraseDups (n.law [c0]) (n.deps [c0])).N0 ≤ N →
      c0.N0 ≤ N := fun N h => by simpa [Cert.of, hκ, Pre.spatialκ] using h
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    have hhi := hh.hi_nonneg (ems_nonneg μ d v)
    refine ⟨fun N hN hN' => (hE 2 two_pos N hN (hi N hN (hN0 N hN'))).1, fun l hl => ?_,
      fun N hN hN' => ⟨?_, fun l hl => ?_⟩⟩
    · rcases spatialκ_lo (by rw [← hκ]; exact hl) with ⟨l0, hl0, rfl, -⟩ | ⟨rfl, hb, -⟩
      · exact mul_pos (by linarith) (hh.1 l0 hl0)
      · obtain ⟨hc, hπ⟩ := hins hb
        exact mul_pos hπ (by positivity)
    · have hq2 : ems μ od w N = q N * ems μ d v N + (1 - q N) * c ^ 2 := (hE 2 two_pos N hN (hi N hN (hN0 N hN'))).2
      obtain ⟨hq1, hq1'⟩ := hqb N hN
      have hx := (hh.2 N hN (hN0 N hN')).1
      have hv0 := ems_nonneg μ d v N
      have h1 := mul_le_mul_of_nonneg_right (by linarith : q N ≤ 1) hv0
      have h2 := mul_le_mul_of_nonneg_right (by linarith : 1 - q N ≤ πhi) (sq_nonneg c)
      simp only [Cert.of, hκ, Pre.spatialκ]
      calc ems μ od w N = q N * ems μ d v N + (1 - q N) * c ^ 2 := hq2
        _ ≤ c0.hi * N ^ (2 * val A r c0.exp) + πhi * c ^ 2 := by linarith
        _ ≤ (c0.hi + πhi * c ^ 2) * N ^ (2 * val A r e) :=
          add_const_le_rpow hN (by linarith) hhi (mul_nonneg hπhi (sq_nonneg c)) (by simpa using hB 2 two_pos)
    · have hq2 : ems μ od w N = q N * ems μ d v N + (1 - q N) * c ^ 2 := (hE 2 two_pos N hN (hi N hN (hN0 N hN'))).2
      obtain ⟨hq1, hq1'⟩ := hqb N hN
      have hv0 := ems_nonneg μ d v N
      have hc2 := mul_nonneg (by linarith : (0 : ℝ) ≤ 1 - q N) (sq_nonneg c)
      rcases spatialκ_lo (by rw [← hκ]; exact hl) with ⟨l0, hl0, rfl, hcase⟩ | ⟨rfl, hb, hle1⟩
      · have hev : val A r e = val A r c0.exp := val_congr fun z => by
          rw [hget]
          rcases hcase with hb | hb
          · simp [hb]
          · have h0z : 0 ≤ get c0.exp z := by simpa using (le_true_iff _ _).mp hb z
            simp [h0z]
        have hlx := (hh.2 N hN (hN0 N hN')).2 l0 hl0
        have h1 := mul_le_mul_of_nonneg_right hq1 hv0
        have h2 := mul_le_mul_of_nonneg_left hlx (by linarith : (0 : ℝ) ≤ 1 - πhi)
        rw [hq2]
        simp only [Cert.of, hev] at hlx ⊢
        linarith
      · have he0 : val A r e = 0 := by
          rw [← val_one A r]
          exact val_congr fun z => by
            have hz0 : get c0.exp z ≤ 0 := by simpa using (le_true_iff _ _).mp hle1 z
            simp [hget, hb, hz0]
        have h1 := mul_nonneg (by linarith : (0 : ℝ) ≤ q N) hv0
        have h2 := mul_le_mul_of_nonneg_right hq1' (sq_nonneg c)
        rw [hq2]
        simp only [Cert.of, he0, mul_zero, Real.rpow_zero, mul_one]
        linarith
  · obtain ⟨hi, hh⟩ := h0.1 fun s hs => hasm s (hst s hs)
    obtain ⟨hl, hdp, hm⟩ := h0.2 fun s hs => hasm s (hst s hs)
    have hl4 := m4e_sound hi hh hl
    obtain ⟨hdw, hmw⟩ := n.facts_of_outMeas hout (.cons ⟨hdp, hm⟩ .nil)
    refine ⟨⟨fun M' hM' N hN hN' => ?_, fun T hT => by simp [Cert.of, hlaw, Pre.spatialLaw] at hT,
      fun _ h => by simp [Cert.of, hlaw, Pre.spatialLaw] at h⟩, hdw, hmw⟩
    simp only [Cert.of, hlaw, Pre.spatialLaw, Option.map_eq_some_iff] at hM'
    obtain ⟨M, hM, rfl⟩ := hM'
    obtain ⟨hi4, hle⟩ := hl4.1 M hM N hN (hN0 N hN')
    obtain ⟨hI, hq4⟩ := hE 4 (by norm_num) N hN hi4
    obtain ⟨hq1, hq1'⟩ := hqb N hN
    have h40 : 0 ≤ ∫ ω, ms4 (d N) (v N ω) ∂μ := integral_nonneg fun ω => ms4_nonneg _ _
    have h1 := mul_le_mul_of_nonneg_right (by linarith : q N ≤ 1) h40
    have h2 := mul_le_mul_of_nonneg_right (by linarith : 1 - q N ≤ πhi) (by positivity : (0 : ℝ) ≤ c ^ 4)
    refine ⟨hI, hq4.trans_le ?_⟩
    calc q N * ∫ ω, ms4 (d N) (v N ω) ∂μ + (1 - q N) * c ^ 4
          ≤ M * N ^ (4 * val A r c0.exp) + πhi * c ^ 4 := by
          linarith
      _ ≤ (M + πhi * c ^ 4) * N ^ (4 * val A r e) :=
          add_const_le_rpow hN (by linarith) (m4_nonneg hl4 hM) (mul_nonneg hπhi (by positivity))
            (by simpa using hB 4 (by norm_num))

end TensorEngine.AbsInt
