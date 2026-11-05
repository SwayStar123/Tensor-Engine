/- Local soundness at init under `Pre/AddMore.lean` of the sums with orthogonal parts (`add` of independent inputs one
   of them centred, `Cert.orth`; `offset` of a centred input; `bias` / `score_bias` by a fresh mean-zero draw): the
   output's expected mean square is the sum of its parts' (claims.ADD_FORWARD, `add_forward_identity_holds`), so it
   holds `termsκ` (`within_terms`) at the generated rule's exponent, the max of the terms. Witnesses:
   `Kinds/OrthWitness.lean`. -/
import TensorEngine.AbsInt.Kinds.Add
import TensorEngine.AbsInt.Kinds.Linear
import TensorEngine.AbsInt.Pre.AddMore
import TensorEngine.Proofs.RuleCheck.Lower2

namespace TensorEngine.AbsInt

open Rules Exp Claims MeasureTheory ProbabilityTheory

variable {A : Finset String} {r : String → ℝ}

/-! ### A sum of terms -/

theorem val_congr {e e' : Exp} (h : ∀ z, get e z = get e' z) : val A r e = val A r e' := by
  simp only [val, h]

theorem Within.mono_N0 {hi N0 N0' : ℝ} {lo : Option ℝ} {s q : ℝ → ℝ} (h : Within hi lo N0 s q) (hN : N0 ≤ N0') :
    Within hi lo N0' s q :=
  ⟨h.1, fun N hN1 hN0 => h.2 N hN1 (hN.trans hN0)⟩

theorem forall₂_exists_left {α β : Type*} {R : α → β → Prop} {l₁ : List α} {l₂ : List β} (h : List.Forall₂ R l₁ l₂)
    {a : α} (ha : a ∈ l₁) : ∃ b ∈ l₂, R a b := by
  induction h with
  | nil => simp at ha
  | cons hab _ ih =>
    rcases List.mem_cons.mp ha with rfl | ha
    · exact ⟨_, List.mem_cons_self .., hab⟩
    · obtain ⟨b, hb, hr⟩ := ih ha
      exact ⟨b, List.mem_cons_of_mem _ hb, hr⟩

/-- **A sum of terms holds `termsκ`.** Quantities `t.2` within their terms' constants at their exponents (componentwise
    those of the rule's terms `es`, whose max is `m`), nonnegative, summing to `qz` beyond `N0`: `qz` lies within the
    sum of the upper constants and the dominant terms' lower constants at `m`. -/
theorem within_terms (hr : ∀ a, 0 ≤ r a) {es : List Exp} {m : Exp} (hmax : maxList es = some m) {N0 : ℝ}
    {qz : ℝ → ℝ} (ts : List (Term × (ℝ → ℝ))) (hes : List.Forall₂ (fun t e => ∀ z, get t.1.1 z = get e z) ts es)
    (hq : ∀ t ∈ ts, Within t.1.2.1 t.1.2.2 N0 (fun N => N ^ (2 * val A r t.1.1)) t.2)
    (h0 : ∀ t ∈ ts, ∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 ≤ t.2 N)
    (hsum : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → qz N = (ts.map fun t => t.2 N).sum) :
    Within (termsκ (ts.map (·.1)) N0).1 (termsκ (ts.map (·.1)) N0).2.1 N0 (fun N => N ^ (2 * val A r m)) qz := by
  have hup : ∀ t ∈ ts, val A r t.1.1 ≤ val A r m := fun t ht => by
    obtain ⟨e, he, hte⟩ := forall₂_exists_left hes ht
    rw [val_congr hte]
    exact val_le_maxList A r hr hmax e he
  have hdom : ∀ t ∈ ts, ((ts.map (·.1)).map (·.1)).all (fun e => e.le t.1.1) = true →
      val A r t.1.1 = val A r m := fun t ht hall => by
    obtain ⟨e, he, hte⟩ := forall₂_exists_left hes ht
    have hall' : es.all (fun e' => e'.le e) = true := by
      rw [List.all_eq_true] at hall ⊢
      intro e' he'
      obtain ⟨t', ht', hte'⟩ := forall₂_exists_left hes.flip he'
      have := (le_true_iff _ _).mp (hall t'.1.1 (by simp only [List.map_map]; exact List.mem_map_of_mem ht'))
      exact (le_true_iff _ _).mpr fun z => by rw [← hte', ← hte]; exact this z
    rw [val_congr hte, val_maxList_of_dom hr hmax he hall']
  have hfilt : termsDom (ts.map (·.1)) =
      (ts.filter fun t => ((ts.map (·.1)).map (·.1)).all fun e => e.le t.1.1).map (·.1) := by
    simp only [termsDom, List.filter_map]
    rfl
  have hlo : ∀ l, termsLo (ts.map (·.1)) = some l → 0 < l ∧ ∀ N : ℝ, 1 ≤ N → N0 ≤ N →
      l * N ^ (2 * val A r m) ≤ qz N := by
    intro l hl
    unfold termsLo at hl
    split_ifs at hl with hany
    cases hl
    rw [hfilt] at hany ⊢
    set F := ts.filter fun t => ((ts.map (·.1)).map (·.1)).all fun e => e.le t.1.1
    have hFs : F.Sublist ts := List.filter_sublist
    have hlo0 : ∀ t ∈ ts, ∀ l, t.1.2.2 = some l → 0 < l := fun t ht l hl => (hq t ht).1 l hl
    have hg0 : ∀ x ∈ (F.map (·.1)).map (·.2.2.getD 0), 0 ≤ x := by
      simp only [List.map_map, List.mem_map]
      rintro x ⟨t, ht, rfl⟩
      cases hlt : t.1.2.2 with
      | none => simp [hlt]
      | some l => simpa [hlt] using (hlo0 t (hFs.subset ht) l hlt).le
    refine ⟨?_, fun N hN hN0 => ?_⟩
    · obtain ⟨t, ht, hts⟩ := List.any_eq_true.mp hany
      obtain ⟨t', ht', rfl⟩ := List.mem_map.mp ht
      obtain ⟨l, hl⟩ := Option.isSome_iff_exists.mp hts
      have hmem : l ∈ (F.map (·.1)).map (·.2.2.getD 0) := List.mem_map.mpr ⟨t'.1, ht, by simp [hl]⟩
      exact (hlo0 t' (hFs.subset ht') l hl).trans_le (List.single_le_sum hg0 l hmem)
    rw [hsum N hN hN0, List.map_map, ← List.sum_map_mul_right]
    refine le_trans (List.sum_le_sum fun t ht => ?_) ((hFs.map _).sum_le_sum fun x hx => ?_)
    · have hval := hdom t (hFs.subset ht) (List.mem_filter.mp ht).2
      simp only [Function.comp_apply]
      cases hlt : t.1.2.2 with
      | none => simpa using h0 t (hFs.subset ht) N hN hN0
      | some l => simpa [hlt, hval] using ((hq t (hFs.subset ht)).2 N hN hN0).2 l hlt
    · obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
      exact h0 t ht N hN hN0
  refine ⟨fun l hl => (hlo l hl).1, fun N hN hN0 => ⟨?_, fun l hl => (hlo l hl).2 N hN hN0⟩⟩
  simp only [termsκ, List.map_map]
  rw [hsum N hN hN0, ← List.sum_map_mul_right]
  refine List.sum_le_sum fun t ht => ?_
  have hu := ((hq t ht).2 N hN hN0).1
  have hP : 0 < N ^ (2 * val A r t.1.1) := Real.rpow_pos_of_pos (by linarith) _
  have hhi : 0 ≤ t.1.2.1 := nonneg_of_mul_nonneg_left ((h0 t ht N hN hN0).trans hu) hP
  exact hu.trans (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by linarith [hup t ht])) hhi)

/-- A weighted average within the weights' bounds. -/
theorem sum_weighted {d : ℕ} {s β : ℕ → ℝ} {L U : ℝ} (hβ : ∀ j < d, 0 ≤ β j) (hs : ∀ j < d, L ≤ s j ∧ s j ≤ U) :
    L * ((∑ j ∈ Finset.range d, β j) / d) ≤ (∑ j ∈ Finset.range d, s j * β j) / d ∧
      (∑ j ∈ Finset.range d, s j * β j) / d ≤ U * ((∑ j ∈ Finset.range d, β j) / d) := by
  rw [← mul_div_assoc, ← mul_div_assoc, Finset.mul_sum, Finset.mul_sum]
  refine ⟨div_le_div_of_nonneg_right (Finset.sum_le_sum fun j hj => ?_) (Nat.cast_nonneg _),
    div_le_div_of_nonneg_right (Finset.sum_le_sum fun j hj => ?_) (Nat.cast_nonneg _)⟩
  · exact mul_le_mul_of_nonneg_right (hs j (Finset.mem_range.mp hj)).1 (hβ j (Finset.mem_range.mp hj))
  · exact mul_le_mul_of_nonneg_right (hs j (Finset.mem_range.mp hj)).2 (hβ j (Finset.mem_range.mp hj))

/-- A quantity within `[sLo, sHi] N^(2σ)` times one within `(hi, lo)` at `e` lies within `(sHi hi, sLo lo)` at
    `σ + e`. -/
theorem within_weighted {hi N0 sLo sHi : ℝ} {lo : Option ℝ} {e σ : Exp} {qb T : ℝ → ℝ} (hsLo : 0 < sLo)
    (h : Within hi lo N0 (fun N => N ^ (2 * val A r e)) qb)
    (hT : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → sLo * N ^ (2 * val A r σ) * qb N ≤ T N ∧
      T N ≤ sHi * N ^ (2 * val A r σ) * qb N ∧ 0 ≤ sHi ∧ 0 ≤ qb N) :
    Within (sHi * hi) (lo.map (sLo * ·)) N0 (fun N => N ^ (2 * val A r (σ.add e))) T := by
  refine ⟨fun l hl => ?_, fun N hN hN0 => ?_⟩
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
    exact mul_pos hsLo (h.1 l0 hl0)
  obtain ⟨hlo, hup, hs, hq⟩ := hT N hN hN0
  have hP : 0 ≤ N ^ (2 * val A r σ) := Real.rpow_nonneg (by linarith) _
  have hsplit : N ^ (2 * val A r (σ.add e)) = N ^ (2 * val A r σ) * N ^ (2 * val A r e) := by
    rw [val_add, mul_add, Real.rpow_add (by linarith)]
  dsimp only
  rw [hsplit]
  refine ⟨hup.trans ?_, fun l hl => ?_⟩
  · calc sHi * N ^ (2 * val A r σ) * qb N ≤ sHi * N ^ (2 * val A r σ) * (hi * N ^ (2 * val A r e)) :=
          mul_le_mul_of_nonneg_left (h.2 N hN hN0).1 (mul_nonneg hs hP)
      _ = _ := by ring
  · obtain ⟨l0, hl0, rfl⟩ := Option.map_eq_some_iff.mp hl
    calc sLo * l0 * (N ^ (2 * val A r σ) * N ^ (2 * val A r e))
        = sLo * N ^ (2 * val A r σ) * (l0 * N ^ (2 * val A r e)) := by ring
      _ ≤ sLo * N ^ (2 * val A r σ) * qb N :=
          mul_le_mul_of_nonneg_left ((h.2 N hN hN0).2 l0 hl0) (mul_nonneg hsLo.le hP)
      _ ≤ T N := hlo

/-! ### Orthogonal parts -/

section rule

variable {op : OpInfo} {inputs : List ℕ} {p : Option ParamScales} {ctx : Ctx}

/-- A max of two exponents is their componentwise max. -/
theorem maxList_pair {a b m : Exp} (h : maxList [a, b] = some m) : ∀ z, get m z = max (get a z) (get b z) := by
  simp only [maxList, List.foldl_cons, List.foldl_nil, Option.some.injEq] at h
  subst h
  simp

theorem get_one_add (e : Exp) (z : String) : get (one.add e) z = get e z := by simp

/-- The engine's `add` exponent (claims.ADD_FORWARD): the max of its terms `a`, `b`. -/
theorem add_terms (hk : op.kind = "add") (hng : pretrainedShape p = false) {x y m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x, y] = some m) : maxList [one.add x, one.add y] = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, nth, need, Claim.exponent, ADD_FORWARD, Claim.termValue] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  exact hmax

/-- The engine's `offset` exponent (claims.ADD_FORWARD with the constant's `b = 0`): the max of `x` and `0`. -/
theorem offset_terms (hk : op.kind = "offset") (hng : pretrainedShape p = false) {x m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x] = some m) : maxList [one.add x, one.add one] = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp [forwardPrim, hk, nth, need, Claim.exponent, ADD_FORWARD, Claim.termValue] at hrun
  obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
  exact hmax

/-- The engine's `bias` / `score_bias` exponent (claims.ADD_FORWARD with `b` the random part σ): the max of `x`, `σ`. -/
theorem bias_terms (hk : op.kind = "bias" ∨ op.kind = "score_bias") {σ : Exp} {mu g : Option Exp}
    (hp : p = some ⟨some σ, mu, g⟩) (hng : pretrainedShape p = false) {x m : Exp}
    (h : (forwardNode op inputs p ctx).rule [x] = some m) : maxList [one.add x, one.add σ] = some m := by
  obtain ⟨ts, eff, hrun, -, hmax⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  subst hp
  rcases hk with hk | hk <;>
  · simp [forwardPrim, hk, nth, need, Claim.exponent, ADD_FORWARD, Claim.termValue] at hrun
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj hrun)
    exact hmax

end rule

variable {Ω : Type*} [MeasurableSpace Ω]

/-- A Gaussian mixture is centred. -/
theorem integral_gaussMix_eq_zero {μ : Measure Ω} {X : Ω → ℝ} {ρ : Measure NNReal} (h : HasLaw X (gaussMix ρ) μ) :
    ∫ ω, X ω ∂μ = 0 := by
  have hn := hasLaw_gaussMix_const_mul h (-1)
  have hρ : (ρ.map fun v => ((-1 : ℝ) ^ 2).toNNReal * v) = ρ := by simp
  rw [hρ] at hn
  have e1 := h.integral_eq
  have e2 := hn.integral_eq
  simp only [neg_one_mul, integral_neg] at e2
  linarith

/-- Independent entries one of them centred are orthogonal. -/
theorem integral_mul_eq_zero_of_indep {μ : Measure Ω} {X Y : Ω → ℝ} (h : IndepFun X Y μ)
    (hX : AEStronglyMeasurable X μ) (hY : AEStronglyMeasurable Y μ) (h0 : ∫ ω, X ω ∂μ = 0 ∨ ∫ ω, Y ω ∂μ = 0) :
    ∫ ω, X ω * Y ω ∂μ = 0 := by
  rw [h.integral_fun_mul_eq_mul_integral hX hY]
  rcases h0 with h0 | h0 <;> simp [h0]

/-- The expected mean square is the average of the entries' second moments. -/
theorem ms_integral {μ : Measure Ω} {d : ℕ} {v : Ω → ℕ → ℝ} (h : ∀ j < d, Integrable (fun ω => v ω j ^ 2) μ) :
    Integrable (fun ω => ms d (v ω)) μ ∧ ∫ ω, ms d (v ω) ∂μ = (∑ j ∈ Finset.range d, ∫ ω, v ω j ^ 2 ∂μ) / d := by
  have hint : ∀ j ∈ Finset.range d, Integrable (fun ω => v ω j ^ 2) μ := fun j hj => h j (Finset.mem_range.mp hj)
  refine ⟨(integrable_finsetSum _ hint).div_const _, ?_⟩
  simp only [ms]
  rw [integral_div, integral_finsetSum _ hint]

/-- The witnesses' width `⌈N⌉` is nonzero on the ray. -/
theorem ceil_ne_zero {N : ℝ} (hN : 1 ≤ N) : ⌈N⌉₊ ≠ 0 := (Nat.ceil_pos.mpr (by linarith)).ne'

omit [MeasurableSpace Ω] in
/-- An entry of a vector measurable for `m` is measurable for `m`. -/
theorem measurable_entry {m : MeasurableSpace Ω} {d : ℕ} {v : Ω → ℕ → ℝ}
    (h : Measurable[m] fun ω (j : Fin d) => v ω j) {j : ℕ} (hj : j < d) : Measurable[m] fun ω => v ω j :=
  (measurable_pi_apply (⟨j, hj⟩ : Fin d)).comp h

/-- **Orthogonal parts' mean squares add** (claims.ADD_FORWARD, `add_forward_identity_holds` per entry): entries in
    L² with `E a_j b_j = 0` give `E ms(a + b) = E ms(a) + E ms(b)`, the sum's mean square integrable. -/
theorem ems_add_orth {μ : Measure Ω} [IsProbabilityMeasure μ] {d : ℕ} {a b : Ω → ℕ → ℝ}
    (ha : ∀ j < d, MemLp (fun ω => a ω j) 2 μ) (hb : ∀ j < d, MemLp (fun ω => b ω j) 2 μ)
    (hab : ∀ j < d, ∫ ω, a ω j * b ω j ∂μ = 0) :
    Integrable (fun ω => ms d fun j => Ops.biasAdd (a ω j) (b ω j)) μ ∧
      ∫ ω, ms d (fun j => Ops.biasAdd (a ω j) (b ω j)) ∂μ = ∫ ω, ms d (a ω) ∂μ + ∫ ω, ms d (b ω) ∂μ := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  have : IsProbabilityMeasure (volume : Measure Ω) := (inferInstance : IsProbabilityMeasure μ)
  have hz : ∀ j < d, Integrable (fun ω => Ops.biasAdd (a ω j) (b ω j) ^ 2) μ := fun j hj =>
    ((ha j hj).add (hb j hj)).integrable_sq
  obtain ⟨iz, ez⟩ := ms_integral hz
  refine ⟨iz, ?_⟩
  rw [ez, (ms_integral fun j hj => (ha j hj).integrable_sq).2, (ms_integral fun j hj => (hb j hj).integrable_sq).2,
    ← add_div, ← Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun j hj => (add_forward_identity_holds (fun ω => a ω j) (fun ω => b ω j) 0).1
    (ha j (Finset.mem_range.mp hj)) (hb j (Finset.mem_range.mp hj)) (hab j (Finset.mem_range.mp hj))

/-- **A centred tensor offset by a fixed table** (claims.ADD_FORWARD's constant part, `add_forward_identity_holds`
    per entry): `E ms(x + c) = E ms(x) + ms(c)`, integrable. -/
theorem ems_offset {μ : Measure Ω} [IsProbabilityMeasure μ] {d : ℕ} {x : Ω → ℕ → ℝ} {c : ℕ → ℝ}
    (hx : ∀ j < d, MemLp (fun ω => x ω j) 2 μ) (h0 : ∀ j < d, ∫ ω, x ω j ∂μ = 0) :
    Integrable (fun ω => ms d fun j => Ops.offsetBy (x ω j) (c j)) μ ∧
      ∫ ω, ms d (fun j => Ops.offsetBy (x ω j) (c j)) ∂μ = ∫ ω, ms d (x ω) ∂μ + ms d c := by
  let _ : MeasureSpace Ω := ⟨μ⟩
  have : IsProbabilityMeasure (volume : Measure Ω) := (inferInstance : IsProbabilityMeasure μ)
  have hz : ∀ j < d, Integrable (fun ω => Ops.offsetBy (x ω j) (c j) ^ 2) μ := fun j hj =>
    ((hx j hj).add (memLp_const (c j))).integrable_sq
  obtain ⟨iz, ez⟩ := ms_integral hz
  refine ⟨iz, ?_⟩
  rw [ez, (ms_integral fun j hj => (hx j hj).integrable_sq).2, ms, ← add_div, ← Finset.sum_add_distrib]
  congr 1
  exact Finset.sum_congr rfl fun j hj => (add_forward_identity_holds (fun ω => x ω j) (fun _ => 0) (c j)).2
    (hx j (Finset.mem_range.mp hj)) (h0 j (Finset.mem_range.mp hj))

/-- Two inputs' certificates from the node's (as `certify_one`). -/
theorem certify_two {asm : String → Prop} {S : String → ℝ → MeasurableSpace Ω} {n : Node Ω} {μ : Measure Ω}
    {d1 d2 : ℝ → ℕ} {v1 v2 : ℝ → Ω → ℕ → ℝ} {ins : Inputs Ω} (hd : ins.dims = [d1, d2]) (hv : ins.vals = [v1, v2])
    {cs : List Cert} {c : Cert} (hcs : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs)
    (h : n.certify cs = some c) :
    ∃ c1 c2 e, cs = [c1, c2] ∧ ConcF A r asm S μ d1 v1 c1 ∧ ConcF A r asm S μ d2 v2 c2 ∧
      n.rule.rule [c1.exp, c2.exp] = some e ∧
      n.fresh [c1, c2] = true ∧
      c = Cert.of e (n.κ [c1, c2]) (n.stated ++ [c1, c2].flatMap (·.stated)).eraseDups (n.law [c1, c2])
        (n.deps [c1, c2]) := by
  rw [hd, hv] at hcs
  obtain ⟨c1, c2, h1, h2, rfl⟩ : ∃ c1 c2, ConcF A r asm S μ d1 v1 c1 ∧ ConcF A r asm S μ d2 v2 c2 ∧ cs = [c1, c2] := by
    cases hcs with
    | cons h1 h2 => cases h2 with
      | cons h3 h4 => cases h4; exact ⟨_, _, h1, h3, rfl⟩
  unfold Node.certify at h
  split at h
  · rename_i hf
    obtain ⟨e, he, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨c1, c2, e, rfl, h1, h2, he, hf, rfl⟩
  · simp at h

/-- Two certificates certifying orthogonal tensors (`Cert.orth`): their sources, disjoint, and a mixture law. -/
theorem Cert.orth_spec {ca cb : Cert} (h : ca.orth cb = true) :
    ∃ Da Db, ca.deps = some Da ∧ cb.deps = some Db ∧ (∀ l ∈ Da, l ∉ Db) ∧
      ((∃ T, ca.law.gmix = some T) ∨ ∃ T, cb.law.gmix = some T) := by
  unfold Cert.orth at h
  cases ha : ca.deps with
  | none => simp [ha] at h
  | some Da =>
    cases hb : cb.deps with
    | none => simp [ha, hb] at h
    | some Db =>
      simp only [ha, hb, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Option.isSome_iff_exists] at h
      exact ⟨Da, Db, rfl, rfl, fun l hl hm => by simpa [hm] using h.1 l hl, h.2⟩

/-- Tensors of disjoint sources are independent (`Sources`). -/
theorem indepFun_of_disjoint {S : String → ℝ → MeasurableSpace Ω} {μ : Measure Ω} (hS : Sources S μ) {N : ℝ}
    {Da Db : List String} (hD : ∀ l ∈ Da, l ∉ Db) {β γ : Type*} [MeasurableSpace β] [MeasurableSpace γ] {f : Ω → β}
    {g : Ω → γ} (hf : Measurable[⨆ l ∈ Da, S l N] f) (hg : Measurable[⨆ l ∈ Db, S l N] g) : IndepFun f g μ := by
  rw [IndepFun_iff_Indep]
  exact indep_of_indep_of_le ((hS N).2 {l | l ∈ Da} {l | l ∈ Db} (Set.disjoint_left.mpr hD)) hf.comap_le hg.comap_le

/-- An entry of a certified tensor (with the certificate's integrable mean square, measurable entries) is in L². -/
theorem memLp_entry {μ : Measure Ω} {d : ℕ} {v : Ω → ℕ → ℝ} (hms : Integrable (fun ω => ms d (v ω)) μ)
    (hm : Measurable fun ω (j : Fin d) => v ω j) {j : ℕ} (hj : j < d) : MemLp (fun ω => v ω j) 2 μ :=
  memLp_of_ms hms hj (measurable_entry hm hj).aestronglyMeasurable

/-- A Gaussian-mixture law fact centres the entries beyond its threshold. -/
theorem centred_of_gmix {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {e N0 T : ℝ} {L : Law}
    (h : LawHolds μ d v e N0 L) (hT : L.gmix = some T) {N : ℝ} (hN : 1 ≤ N) (hN0 : N0 ≤ N) :
    ∀ j < d N, ∫ ω, v N ω j ∂μ = 0 := by
  obtain ⟨ρ, hρ⟩ := h.2 T hT N hN hN0
  exact fun j hj => integral_gaussMix_eq_zero (hρ j hj).1

theorem forall_mem_two {α : Type*} {P : α → Prop} {a b : α} (ha : P a) (hb : P b) : ∀ t ∈ [a, b], P t := by
  simp [ha, hb]

/-- The stated assumptions of a node's certificate cover each input's. -/
theorem stated_two {st : List String} {asm : String → Prop} {ca cb : Cert}
    (h : ∀ s ∈ (st ++ [ca, cb].flatMap (·.stated)).eraseDups, asm s) :
    (∀ s ∈ ca.stated, asm s) ∧ ∀ s ∈ cb.stated, asm s :=
  ⟨fun s hs => h s (stated_sub (fun s hs => List.mem_flatMap.mpr ⟨ca, by simp, hs⟩) s hs),
    fun s hs => h s (stated_sub (fun s hs => List.mem_flatMap.mpr ⟨cb, by simp, hs⟩) s hs)⟩

/-! ### `add` of orthogonal inputs -/

/-- **`add` of orthogonal inputs is sound at init** (`Pre.addOrthogonal`): for orthogonal certificates (`Cert.orth`:
    disjoint sources, independent under `Sources`, one a Gaussian mixture, centred) the sum's expected mean square is
    the sum of the inputs' (`ems_add_orth`), so the sum holds `termsκ` of their terms at the engine's exponent (the
    max, claims.ADD_FORWARD): hi = hi_a + hi_b, lo the dominant inputs' lower constants' sum, beyond the larger
    threshold; otherwise `add_kindSound`'s constants. Law `addLaw`, the union of the sources. -/
theorem add_orth_kindSound : KindSound "add" (Pre.addOrthogonal (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨va, vb, hdims, hvals, hex, hκ, hlaw, hng, hS, hμ⟩ cs c hcs hm hc
  obtain ⟨ca, cb, e, rfl, h1, h2, hrule, -, hcdef⟩ := certify_two hdims hvals hcs hc
  cases ho : ca.orth cb with
  | false =>
    have hc' : ({ n with κ := addκ A r } : Node Ω).certify [ca, cb] = n.certify [ca, cb] := by
      simp [Node.certify, Node.fresh, Node.rule, Node.stated, Node.deps, hκ, addOrthκ, ho]
    exact add_kindSound A r hr asm S { n with κ := addκ A r } μ ins od hk ⟨va, vb, hdims, hvals, hex, rfl, hlaw, hng⟩
      [ca, cb] c hcs hm (hc'.trans hc)
  | true =>
  subst hcdef
  obtain ⟨Da, Db, hDa, hDb, hD, hg⟩ := Cert.orth_spec ho
  have hmax := add_terms hk hng hrule
  have hget : ∀ z, get e z = max (get ca.exp z) (get cb.exp z) := fun z => by simp [maxList_pair hmax z]
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.biasAdd (va N ω j) (vb N ω j) := by
    funext N ω j
    simp [hex, hvals, addExec]
  rw [hexec]
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨ia, hca1⟩ := h1.1 sa
    obtain ⟨ib, hcb1⟩ := h2.1 sb
    obtain ⟨la, da, ma⟩ := h1.2 sa
    obtain ⟨lb, db, mb⟩ := h2.2 sb
    rw [hDa] at da
    rw [hDb] at db
    have horth : ∀ N : ℝ, 1 ≤ N → max ca.N0 cb.N0 ≤ N → ∀ j < od N, ∫ ω, va N ω j * vb N ω j ∂μ = 0 := by
      intro N hN hN0 j hj
      refine integral_mul_eq_zero_of_indep ((indepFun_of_disjoint hS hD (da N hN) (db N hN)).comp
        (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))) (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))))
        (measurable_entry (ma N hN) hj).aestronglyMeasurable (measurable_entry (mb N hN) hj).aestronglyMeasurable ?_
      rcases hg with ⟨T, hT⟩ | ⟨T, hT⟩
      · exact Or.inl (centred_of_gmix la hT hN ((le_max_left _ _).trans hN0) j hj)
      · exact Or.inr (centred_of_gmix lb hT hN ((le_max_right _ _).trans hN0) j hj)
    refine ⟨(add_local hr [] hget ma mb ia ib hca1 hcb1).1, ?_⟩
    have hκ' : n.κ [ca, cb] = termsκ [ca.term, cb.term] (max ca.N0 cb.N0) := by simp [hκ, addOrthκ, ho]
    rw [Holds, Cert.of, hκ']
    exact within_terms hr hmax [(ca.term, ems μ od va), (cb.term, ems μ od vb)]
      (.cons (fun z => (get_one_add _ z).symm) (.cons (fun z => (get_one_add _ z).symm) .nil))
      (forall_mem_two (hca1.mono_N0 (le_max_left _ _)) (hcb1.mono_N0 (le_max_right _ _)))
      (forall_mem_two (fun N _ _ => ems_nonneg μ od va N) (fun N _ _ => ems_nonneg μ od vb N))
      fun N hN hN0 => by
        rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons, List.sum_nil, add_zero]
        exact (ems_add_orth (fun j hj => memLp_entry (ia N hN) (ma N hN) hj)
          (fun j hj => memLp_entry (ib N hN) (mb N hN) hj) (horth N hN hN0)).2
  · obtain ⟨sa, sb⟩ := stated_two hasm
    obtain ⟨ia, hca1⟩ := h1.1 sa
    obtain ⟨ib, hcb1⟩ := h2.1 sb
    obtain ⟨la, da, ma⟩ := h1.2 sa
    obtain ⟨lb, db, mb⟩ := h2.2 sb
    refine ⟨?_, n.facts_of_outMeas (ins := [(od, va), (od, vb)])
      (fun N _ h => measurable_add_vec (h (od, va) (by simp)) (h (od, vb) (by simp)))
      (.cons ⟨da, ma⟩ (.cons ⟨db, mb⟩ .nil))⟩
    simp only [Cert.of, hκ, hlaw, addOrthκ, ho, ↓reduceIte, termsκ]
    exact add_lawHolds ma mb (m4e_sound ia hca1 la) (m4e_sound ib hcb1 lb)
      (val_mono A r hr fun z => by rw [hget]; simp) (val_mono A r hr fun z => by rw [hget]; simp)
      (le_max_left _ _) (le_max_right _ _)

/-! ### `offset` of a centred input -/

/-- A fixed table holds `tableCert` (its mean square within `[cLo, cHi]` beyond `N0`). -/
theorem tableCert_holds {d : ℝ → ℕ} {c : ℝ → ℕ → ℝ} {cLo cHi N0 : ℝ} (hcLo : 0 < cLo)
    (hc : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → cLo ≤ ms (d N) (c N) ∧ ms (d N) (c N) ≤ cHi) :
    Holds A r (fun N => ms (d N) (c N)) (tableCert cLo cHi N0) := by
  refine ⟨fun l hl => by cases hl; exact hcLo, fun N hN hN0 => ?_⟩
  simp only [tableCert, val_one, mul_zero, Real.rpow_zero, mul_one]
  exact ⟨(hc N hN hN0).2, fun l hl => by cases hl; exact (hc N hN hN0).1⟩

/-- **`offset` of a centred input is sound at init** (`Pre.offsetCentered`): for a Gaussian-mixture input (centred
    entries) `E ms(x + c) = E ms(x) + ms(c)` (`ems_offset`), so the output holds `termsκ` of the input's term and the
    table's (exponent 0) at the engine's exponent (max(ξ, 0), claims.ADD_FORWARD): hi = hi_x + cHi, lo the dominant
    terms' lower constants' sum (lo_x if ξ ≥ 0, cLo if ξ ≤ 0 componentwise, lo_x + cLo at ξ = 0), beyond
    max(N0_x, N0); otherwise `addκ` of the input and the table (`add_local`). No law; the input's sources. -/
theorem offset_kindSound (c : ℝ → ℕ → ℝ) (cLo cHi N0 : ℝ) :
    KindSound "offset" (Pre.offsetCentered c cLo cHi N0 (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨v, hd, hv, hex, hκ, hlaw, hng, hμ, hcLo, hc⟩ cs c' hcs _ hc'
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he, -, rfl⟩ := certify_one hd hv hcs hc'
  have hmax := offset_terms hk hng he
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.offsetBy (v N ω j) (c N j) := by
    funext N ω j
    simp [hex, hv, offsetExec]
  rw [hexec]
  have hasm0 : (∀ s ∈ (n.stated ++ cx.stated).eraseDups, asm s) → ∀ s ∈ cx.stated, asm s := fun hasm s hs =>
    hasm s (stated_sub (List.Subset.refl _) s hs)
  have hT := tableCert_holds (A := A) (r := r) hcLo hc
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨ix, hx⟩ := hcx (hasm0 hasm)
    obtain ⟨lx, -, mx⟩ := hfx (hasm0 hasm)
    cases hg : cx.law.gmix with
    | none =>
      have hκ' : n.κ [cx] = addκ A r [cx, tableCert cLo cHi N0] := by simp [hκ, offsetκ, hg]
      rw [hκ']
      have hTe : Holds A r (ems μ od fun N (_ : Ω) => c N) (tableCert cLo cHi N0) := by
        rwa [show ems μ od (fun N (_ : Ω) => c N) = fun N => ms (od N) (c N) from funext fun N => by simp [ems]]
      exact add_local hr [] (fun z => by simp [maxList_pair hmax, tableCert]) mx
        (fun N _ => measurable_const) ix (fun N _ => integrable_const _) hx hTe
    | some T =>
      have hκ' : n.κ [cx] = termsκ [cx.term, (tableCert cLo cHi N0).term] (max cx.N0 N0) := by
        simp [hκ, offsetκ, hg]
      rw [hκ']
      have hmeas : ∀ N : ℝ, 1 ≤ N →
          Measurable fun ω (j : Fin (od N)) => Ops.offsetBy (v N ω j) (c N j) := fun N hN =>
        measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp (mx N hN)).add_const _
      refine ⟨fun N hN => (((ix N hN).add (integrable_const (ms (od N) (c N)))).const_mul 2).mono'
        (measurable_ms (hmeas N hN)).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => by
          rw [Real.norm_of_nonneg (ms_nonneg _ _)]
          exact ms_add_le _ _ _), ?_⟩
      rw [Holds, Cert.of]
      exact within_terms hr hmax [(cx.term, ems μ od v), ((tableCert cLo cHi N0).term, fun N => ms (od N) (c N))]
        (.cons (fun z => (get_one_add _ z).symm) (.cons (fun z => (get_one_add _ z).symm) .nil))
        (forall_mem_two (hx.mono_N0 (le_max_left _ _)) (hT.mono_N0 (le_max_right _ _)))
        (forall_mem_two (fun N _ _ => ems_nonneg μ od v N) (fun N _ _ => ms_nonneg _ _))
        fun N hN hN0 => by
          rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons, List.sum_nil, add_zero]
          exact (ems_offset (c := c N) (fun j hj => memLp_entry (ix N hN) (mx N hN) hj)
            (centred_of_gmix lx hg hN ((le_max_left _ _).trans hN0))).2
  · obtain ⟨-, hxd, mx⟩ := hfx (hasm0 hasm)
    simp only [Cert.of, hlaw]
    exact ⟨lawHolds_unknown _ _ _ _ _, n.facts_of_outMeas (outMeas_one fun N _ h =>
      measurable_pi_iff.mpr fun j => ((measurable_pi_apply j).comp h).add_const _) (.cons ⟨hxd, mx⟩ .nil)⟩

/-! ### `bias` / `score_bias` by a fresh draw -/

omit [MeasurableSpace Ω] in
/-- The own draw `p` of a node with `src = [p]` is absent from a fresh input's sources. -/
theorem fresh_one {n : Node Ω} {p : String} (hsrc : n.op.src = some [p]) {c : Cert} (h : n.fresh [c] = true) :
    ∃ D, c.deps = some D ∧ p ∉ D := by
  cases hD : c.deps with
  | none => simp [Node.fresh, FOp.fresh, hsrc, hD] at h
  | some D => exact ⟨D, rfl, by simpa [Node.fresh, FOp.fresh, hsrc, hD] using h⟩

/-- **`bias` / `score_bias` by a fresh mean-zero draw is sound at init** (`Pre.biasRandom`): the draw `B` of the
    node's parameter `p`, fresh against the input (independent under `Sources`) and centred, so
    `E ms(x + B) = E ms(x) + E ms(B)` (`ems_add_orth`): the output holds `termsκ` of the input's term and the draw's
    `(σ; sLo, sHi)` at the engine's exponent (max(ξ, σ), claims.ADD_FORWARD): hi = hi_x + sHi, lo the dominant terms'
    lower constants' sum, beyond max(N0_x, N0). No law; sources `p` and the input's. -/
theorem biasAdd_kindSound {kind : String} (hkind : kind = "bias" ∨ kind = "score_bias") (C : DrawConsts) :
    KindSound kind (Pre.biasRandom C (Ω := Ω)) := by
  intro A r hr asm S n μ ins od hk ⟨v, σ, mu, g, p, B, hd, hv, hp, hpn, hng, hex, hκ, hlaw, hS, hμ, hsLo, hB, hBm⟩
    cs c hcs _ hc
  have hk' : n.op.op.kind = "bias" ∨ n.op.op.kind = "score_bias" := hk ▸ hkind
  have hsrc : n.op.src = some [p] := by
    rcases hk' with h | h <;> simp [FOp.src, h, drawOf, drawTable, hp, hpn]
  obtain ⟨cx, e, ⟨hcx, hfx⟩, he, hfresh, rfl⟩ := certify_one hd hv hcs hc
  obtain ⟨D, hD, hpD⟩ := fresh_one hsrc hfresh
  have hmax := bias_terms hk' hp hng he
  have hexec : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) = fun N ω j => Ops.biasAdd (v N ω j) (B N ω j) := by
    funext N ω j
    simp [hex, hv, biasExec]
  rw [hexec]
  have hasm0 : (∀ s ∈ (n.stated ++ cx.stated).eraseDups, asm s) → ∀ s ∈ cx.stated, asm s := fun hasm s hs =>
    hasm s (stated_sub (List.Subset.refl _) s hs)
  have hBl2 : ∀ N : ℝ, 1 ≤ N → ∀ j < od N, MemLp (fun ω => B N ω j) 2 μ := fun N hN j hj => ((hB N hN).2 j hj).1
  have hBmeas : ∀ N : ℝ, 1 ≤ N → Measurable fun ω (j : Fin (od N)) => B N ω j := fun N hN =>
    (hB N hN).1.mono ((hS N).1 p) le_rfl
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · obtain ⟨ix, hx⟩ := hcx (hasm0 hasm)
    obtain ⟨-, hxd, mx⟩ := hfx (hasm0 hasm)
    rw [hD] at hxd
    have hsum : ∀ N : ℝ, 1 ≤ N → _ := fun N hN => ems_add_orth (fun j hj => memLp_entry (ix N hN) (mx N hN) hj)
      (hBl2 N hN) fun j hj => integral_mul_eq_zero_of_indep
        ((indepFun_of_sources hS hpD (hB N hN).1 (hxd N hN)).symm.comp
          (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))) (measurable_pi_apply (⟨j, hj⟩ : Fin (od N))))
        (measurable_entry (mx N hN) hj).aestronglyMeasurable (measurable_entry (hBmeas N hN) hj).aestronglyMeasurable
        (Or.inr ((hB N hN).2 j hj).2)
    refine ⟨fun N hN => (hsum N hN).1, ?_⟩
    rw [Holds, Cert.of, hκ, biasκ]
    exact within_terms hr hmax [(cx.term, ems μ od v), ((σ, C.sHi, some C.sLo), ems μ od B)]
      (.cons (fun z => (get_one_add _ z).symm) (.cons (fun z => (get_one_add _ z).symm) .nil))
      (forall_mem_two (hx.mono_N0 (le_max_left _ _)) ⟨fun l hl => by cases hl; exact hsLo, fun N hN hN0 =>
        ⟨(hBm N hN ((le_max_right _ _).trans hN0)).2, fun l hl => by
          cases hl; exact (hBm N hN ((le_max_right _ _).trans hN0)).1⟩⟩)
      (forall_mem_two (fun N _ _ => ems_nonneg μ od v N) (fun N _ _ => ems_nonneg μ od B N))
      fun N hN _ => by
        rw [List.map_cons, List.map_cons, List.map_nil, List.sum_cons, List.sum_cons, List.sum_nil, add_zero]
        exact (hsum N hN).2
  · obtain ⟨-, hxd, mx⟩ := hfx (hasm0 hasm)
    rw [hD] at hxd
    simp only [Cert.of, hlaw]
    refine ⟨lawHolds_unknown _ _ _ _ _, ?_, fun N hN => measurable_add_vec (mx N hN) (hBmeas N hN)⟩
    rw [Node.deps_one hsrc hD]
    intro N hN
    exact measurable_add_vec (measurable_deps_mono (fun l hl => by simp [hl]) (hxd N hN))
      ((hB N hN).1.mono (le_iSup₂ (f := fun l (_ : l ∈ ([p] ++ D).eraseDups) => S l N) p (by simp)) le_rfl)

end TensorEngine.AbsInt
