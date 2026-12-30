/- Soundness of the lookup fact checkers (`Core/Lookup.lean`): `selects` holds exactly where the op's input 0 is a
   graph input (no op of the bound graph produces it) of a lookup encoding, the hypothesis of claim `linear_lookup`
   (a one-hot input, which the declared encoding states); and every rule call the certificate checker replays
   (`Core/CertData.lean`'s `fieldsOf`) reads that decision, whatever the op line, the assumptions or the call set.
   A sign update acts on a one-hot input by one term (`sign_update_onehot`), the fact `Core/Attained.lean`'s
   `oneHotUpdate` reads.
   The read share the core decides (`readShare_sound`) is, up to constants on the ray, the share of an example's uses
   its largest read row holds, the share claim `linear_lookup_rows` bounds a row's gradient by: from above for every
   row and from below for some read row, on its encoding's law and, where it rests on it, the stated uniform id law
   (`Cert.readShare_spec`); every read row holds at least one use. A replayed call reads it and counts it undecided
   only then (`fieldsOf_readShare`). Trusted: the op line's counts (the traced graph's) and that a position index's ids
   are injective within an example (`param_geometry.LOOKUP_ENCODINGS`' collision None). -/
import TensorEngine.Core.CertData
import TensorEngine.Proofs.RuleCheck.Exp
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Basic.Real.Sign

namespace TensorEngine.Core.Lookup

open TensorEngine.Rules

theorem selects_iff (produced : String → Bool) (ins encs : List String) :
    selects produced ins encs = true ↔
      ∃ t e, ins.head? = some t ∧ encs.head? = some e ∧ produced t = false ∧ e ∈ encodings := by
  cases ins <;> cases encs <;> simp [selects]

/-- A sign update `dW = rho * sign G` acting on the one-hot input `e_J` is output `i`'s update `rho * sign (G i J)`:
    one term, nothing to cancel. -/
theorem sign_update_onehot {m n : Nat} (G : Fin m → Fin n → ℝ) (rho : ℝ) (J : Fin n) (i : Fin m) :
    ∑ j, rho * Real.sign (G i j) * (if j = J then 1 else 0) = rho * Real.sign (G i J) := by
  simp

/-- Its magnitude is exactly `|rho|` wherever the gradient entry is nonzero. -/
theorem sign_update_onehot_abs {m n : Nat} (G : Fin m → Fin n → ℝ) (rho : ℝ) (J : Fin n) (i : Fin m)
    (h : G i J ≠ 0) :
    |∑ j, rho * Real.sign (G i j) * (if j = J then 1 else 0)| = |rho| := by
  rw [sign_update_onehot]
  rcases lt_or_gt_of_ne h with h | h
  · simp [Real.sign_of_neg h]
  · simp [Real.sign_of_pos h]

/-- The uses of an example holding id `t`, use `u` holding `ids u`: row `t`'s count. -/
def count {U V : ℕ} (ids : Fin U → Fin V) (t : Fin V) : ℕ := (Finset.univ.filter fun u => ids u = t).card

theorem sum_count {U V : ℕ} (ids : Fin U → Fin V) : ∑ t, count ids t = U := by
  unfold count
  rw [← Finset.card_eq_sum_card_fiberwise (fun u _ => Finset.mem_univ (ids u))]
  simp

theorem count_le {U V : ℕ} (ids : Fin U → Fin V) (t : Fin V) : count ids t ≤ U :=
  (Finset.card_filter_le _ _).trans (by simp)

/-- Injective ids hold at most one use each. -/
theorem count_le_one {U V : ℕ} {ids : Fin U → Fin V} (h : Function.Injective ids) (t : Fin V) :
    count ids t ≤ 1 :=
  Finset.card_le_one.2 fun a ha b hb => h (by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ha hb
    rw [ha, hb])

/-- Pigeonhole: some row holds at least `1 / V` of the uses. -/
theorem exists_inv_le_share {U V : ℕ} (hU : 0 < U) (ids : Fin U → Fin V) :
    ∃ t, 1 / (V : ℝ) ≤ count ids t / U := by
  have hV : (0 : ℝ) < V := by exact_mod_cast Fin.pos (ids ⟨0, hU⟩)
  have hU0 : (0 : ℝ) < U := by exact_mod_cast hU
  obtain ⟨t, -, ht⟩ := Finset.exists_le_of_sum_le (s := Finset.univ) ⟨ids ⟨0, hU⟩, Finset.mem_univ _⟩
    (f := fun _ => (U : ℝ) / V) (g := fun t => (count ids t : ℝ)) (by
      rw [← Nat.cast_sum, sum_count]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [mul_div_cancel₀ _ hV.ne'])
  refine ⟨t, ?_⟩
  rw [div_le_div_iff₀ hV hU0, one_mul]
  rw [div_le_iff₀ hV] at ht
  linarith

/-- A count within `C` of `N^x` from below has its inverse within `C` of `N^-x` from above. -/
theorem inv_le_of_le {N C X x : ℝ} (hN : 0 < N) (hC : 0 < C) (h : C⁻¹ * N ^ x ≤ X) :
    1 / X ≤ C * N ^ (-x) := by
  have hp : 0 < C⁻¹ * N ^ x := by positivity
  calc 1 / X ≤ 1 / (C⁻¹ * N ^ x) := one_div_le_one_div_of_le hp h
    _ = C * N ^ (-x) := by rw [Real.rpow_neg hN.le]; field_simp

/-- And from above, its inverse within `C` of `N^-x` from below. -/
theorem le_inv_of_le {N C X x : ℝ} (hN : 0 < N) (hC : 0 < C) (hX : 0 < X) (h : X ≤ C * N ^ x) :
    C⁻¹ * N ^ (-x) ≤ 1 / X := by
  calc C⁻¹ * N ^ (-x) = 1 / (C * N ^ x) := by rw [Real.rpow_neg hN.le]; field_simp
    _ ≤ 1 / X := one_div_le_one_div_of_le hX h

/-- `readShare` unfolded: injective ids read `1 / uses`, shared ids `max(1 / ids, 1 / uses)`. -/
theorem readShare_get {enc : String} {ids uses r : Exp} {pos : Option Exp} (h : readShare enc ids uses pos = some r)
    (a : String) :
    ∃ injective, laws.lookup enc = some injective ∧
      r.get a = if injective then -uses.get a else max (-ids.get a) (-uses.get a) := by
  unfold readShare at h
  split at h
  · split at h
    · rename_i hl
      cases h
      exact ⟨false, hl, by simp⟩
    · rename_i hl
      split at h
      · cases h
        exact ⟨true, hl, by simp⟩
      · cases h
    · cases h
  · cases h

/-- The read share the core decides (`readShare`, at `r`) on a ray `N`: an example's `U` uses of ids `ids` among `V`
    reached, the two counts within `C` of their exponents on axis `a`, injective where the encoding's law says so
    and, where the share rests on the ids' law (`needsLaw`), every row within `C` of `max(1 / V, 1 / U)`
    (`UNIFORM_GROWTH`). Then every row's share is within `C^2` of `N^r` from above, some read row's within `C` from
    below, and every read row's at least `N^-uses / C`. -/
theorem readShare_sound {enc : String} {idsE usesE r : Exp} {pos : Option Exp}
    (h : readShare enc idsE usesE pos = some r) (a : String)
    {N C : ℝ} (hN : 1 ≤ N) (hC : 1 ≤ C) {U V : ℕ} (hU : 0 < U) (ids : Fin U → Fin V)
    (hV : C⁻¹ * N ^ (idsE.get a : ℝ) ≤ V ∧ (V : ℝ) ≤ C * N ^ (idsE.get a : ℝ))
    (hUc : C⁻¹ * N ^ (usesE.get a : ℝ) ≤ U ∧ (U : ℝ) ≤ C * N ^ (usesE.get a : ℝ))
    (hinj : laws.lookup enc = some true → Function.Injective ids)
    (hlaw : needsLaw enc r = true → ∀ t, (count ids t : ℝ) / U ≤ C * max (1 / (V : ℝ)) (1 / U)) :
    (∀ t, (count ids t : ℝ) / U ≤ C ^ 2 * N ^ (r.get a : ℝ)) ∧
    (∃ t, 0 < count ids t ∧ C⁻¹ * N ^ (r.get a : ℝ) ≤ count ids t / U) ∧
    (∀ t, 0 < count ids t → C⁻¹ * N ^ (-usesE.get a : ℝ) ≤ count ids t / U) := by
  have hN0 : 0 < N := by linarith
  have hC0 : 0 < C := by linarith
  have hU0 : (0 : ℝ) < U := by exact_mod_cast hU
  have hV0 : (0 : ℝ) < V := by exact_mod_cast Fin.pos (ids ⟨0, hU⟩)
  have pmax : ∀ x y : ℝ, N ^ max x y = max (N ^ x) (N ^ y) := fun x y =>
    (Real.monotone_rpow_of_base_ge_one hN).map_max
  have hC2 : 1 ≤ C ^ 2 := one_le_pow₀ hC
  have hCC : C ≤ C ^ 2 := by nlinarith
  have uU : 1 / (U : ℝ) ≤ C * N ^ (-(usesE.get a : ℝ)) := inv_le_of_le hN0 hC0 hUc.1
  have uV : 1 / (V : ℝ) ≤ C * N ^ (-(idsE.get a : ℝ)) := inv_le_of_le hN0 hC0 hV.1
  have lU : C⁻¹ * N ^ (-(usesE.get a : ℝ)) ≤ 1 / (U : ℝ) := le_inv_of_le hN0 hC0 hU0 hUc.2
  have lV : C⁻¹ * N ^ (-(idsE.get a : ℝ)) ≤ 1 / (V : ℝ) := le_inv_of_le hN0 hC0 hV0 hV.2
  have read : ∀ t, 0 < count ids t → 1 / (U : ℝ) ≤ count ids t / U := fun t ht => by
    gcongr
    exact_mod_cast ht
  have floor : ∀ t, 0 < count ids t → C⁻¹ * N ^ (-usesE.get a : ℝ) ≤ count ids t / U := fun t ht => by
    have := read t ht
    linarith
  obtain ⟨inj, hl, hr⟩ := readShare_get h a
  have hr' : (r.get a : ℝ) =
      if inj then -(usesE.get a : ℝ) else max (-(idsE.get a : ℝ)) (-(usesE.get a : ℝ)) := by
    rw [hr]
    split <;> push_cast <;> rfl
  have u0 : 0 < count ids (ids ⟨0, hU⟩) := Finset.card_pos.2 ⟨⟨0, hU⟩, by simp⟩
  refine ⟨fun t => ?_, ?_, floor⟩
  · cases inj
    · by_cases hn : needsLaw enc r = true
      · simp only [Bool.false_eq_true, ↓reduceIte] at hr'
        rw [hr', pmax]
        calc (count ids t : ℝ) / U ≤ C * max (1 / (V : ℝ)) (1 / U) := hlaw hn t
          _ ≤ C * max (C * N ^ (-(idsE.get a : ℝ))) (C * N ^ (-(usesE.get a : ℝ))) := by gcongr
          _ = C ^ 2 * max (N ^ (-(idsE.get a : ℝ))) (N ^ (-(usesE.get a : ℝ))) := by
            rw [← mul_max_of_nonneg _ _ hC0.le]
            ring
      · -- a share at least 0: any law's bound 1
        have hle : Exp.one.le r = true := by
          simpa [needsLaw, hl] using hn
        have h0 : (0 : ℝ) ≤ r.get a := by
          have := (Exp.le_true_iff _ _).1 hle a
          simp only [Exp.get_one] at this
          exact_mod_cast this
        have h1 : (count ids t : ℝ) / U ≤ 1 := by
          rw [div_le_one hU0]
          exact_mod_cast count_le ids t
        have h2 : (1 : ℝ) ≤ N ^ (r.get a : ℝ) := Real.one_le_rpow hN h0
        nlinarith
    · simp only [↓reduceIte] at hr'
      rw [hr']
      have h1 : (count ids t : ℝ) / U ≤ 1 / U := by
        gcongr
        exact_mod_cast count_le_one (hinj hl) t
      have h2 : 0 ≤ N ^ (-(usesE.get a : ℝ)) := by positivity
      nlinarith
  · cases inj
    · simp only [Bool.false_eq_true, ↓reduceIte] at hr'
      obtain ⟨t, ht⟩ := exists_inv_le_share hU ids
      have hpos : 0 < count ids t := by
        by_contra h0
        simp only [not_lt, nonpos_iff_eq_zero] at h0
        simp only [h0, Nat.cast_zero, zero_div] at ht
        have : (0 : ℝ) < 1 / V := by positivity
        linarith
      refine ⟨t, hpos, ?_⟩
      rw [hr', pmax, mul_max_of_nonneg _ _ (inv_nonneg.2 hC0.le)]
      exact max_le (lV.trans ht) (lU.trans (read t hpos))
    · simp only [↓reduceIte] at hr'
      refine ⟨ids ⟨0, hU⟩, u0, ?_⟩
      rw [hr']
      exact floor _ u0

/-- `readShare_sound` is not vacuous: a position index over `N = 4` ids read by its 4 positions, each once, meets
    every hypothesis, and its conclusion is the exact share `1 / 4`. -/
theorem readShare_sound_witness :
    (∀ t, (count (id : Fin 4 → Fin 4) t : ℝ) / 4 ≤ 1 ^ 2 * (4 : ℝ) ^ (-1 : ℝ)) ∧
    (∃ t, 0 < count (id : Fin 4 → Fin 4) t ∧ (1 : ℝ)⁻¹ * (4 : ℝ) ^ (-1 : ℝ) ≤ count (id : Fin 4 → Fin 4) t / 4) := by
  have h : readShare "position_index" [("w", 1)] [("w", 1)] (some [("w", 1)]) = some [("w", -1)] := by
    decide +kernel
  have hp : ((4 : ℕ) : ℝ) = (4 : ℝ) ^ (((Exp.get [("w", 1)] "w" : ℚ)) : ℝ) := by simp [Exp.get]
  obtain ⟨up, ⟨t, ht, lo⟩, -⟩ := readShare_sound h "w" (N := 4) (C := 1) (by norm_num) le_rfl (by norm_num)
    (id : Fin 4 → Fin 4) (by rw [← hp]; norm_num) (by rw [← hp]; norm_num) (fun _ => Function.injective_id)
    (fun hn => absurd hn (by decide +kernel))
  have hr : (((Exp.get [("w", -1)] "w" : ℚ)) : ℝ) = -1 := by simp [Exp.get]
  rw [hr] at up lo
  exact ⟨fun t => by simpa using up t, t, ht, by simpa using lo⟩

end TensorEngine.Core.Lookup

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

theorem callFields_selects (c : Cert) (g : GOp) (call : Call) (factor aa : String) :
    Protocol.bool (callFields c g call factor aa) "selects" = Lookup.selects (produced c) g.ins g.encs := by
  by_cases h : Lookup.selects (produced c) g.ins g.encs <;>
    simp [callFields, h, Protocol.bool, Protocol.str, Protocol.lookupField]

/-- A replayed call's fields read `selects` as `Lookup.selects` decides it on the bound graph. -/
theorem fieldsOf_selects (c : Cert) (k : Nat) (call : Call) (g : GOp) (f : Protocol.Fields) (own : Own)
    (h : fieldsOf c k call = .ok (g, f, own)) :
    Protocol.bool f "selects" = Lookup.selects (produced c) g.ins g.encs := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp only [reduceCtorEq] at h)
    | (cases h; exact callFields_selects ..)

/-- The share `Cert.readShare` decides is `Lookup.readShare` at the op's input 0's encoding and its op line's counts,
    its lookup input selected, with the uniform id law premised for the op where the share rests on it. -/
theorem readShare_spec {c : Cert} {g : GOp} {e : Exp} (h : c.readShare g = some e) :
    Lookup.selects (produced c) g.ins g.encs = true ∧ ∃ enc ids uses, g.encs.head? = some enc ∧
      g.mono "lookup_ids" = some ids ∧ g.mono "lookup_uses" = some uses ∧
      Lookup.readShare enc ids uses (g.mono "positions") = some e ∧
      c.lookupShare g = some (e, Lookup.needsLaw enc e) ∧
      (Lookup.needsLaw enc e = true → c.premised g.out Generated.uniformIdGrowth = true) := by
  unfold Cert.readShare at h
  obtain ⟨⟨e', law⟩, hl, rfl⟩ := Option.map_eq_some_iff.1 h
  have hl' := hl
  unfold Cert.lookupShare at hl
  by_cases hs : Lookup.selects (produced c) g.ins g.encs = true
  swap
  · simp [hs, guard, failure] at hl
  refine ⟨hs, ?_⟩
  simp only [hs, guard, ↓reduceIte] at hl
  cases henc : g.encs.head? with
  | none => simp [henc] at hl
  | some enc =>
    cases hi : g.mono "lookup_ids" with
    | none => simp [henc, hi] at hl
    | some ids =>
      cases hu : g.mono "lookup_uses" with
      | none => simp [henc, hi, hu] at hl
      | some uses =>
        cases hr : Lookup.readShare enc ids uses (g.mono "positions") with
        | none => simp [henc, hi, hu, hr] at hl
        | some s =>
          simp only [henc, hi, hu, hr, bind, Option.bind, pure] at hl
          by_cases hn : (!Lookup.needsLaw enc s || c.premised g.out Generated.uniformIdGrowth) = true
          · simp only [hn, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hl
            obtain ⟨rfl, rfl⟩ := hl
            refine ⟨enc, ids, uses, rfl, rfl, rfl, hr, hl', fun hn' => ?_⟩
            simpa [hn'] using hn
          · simp [hn, failure] at hl

/-- Every replay of a lookup op whose share the core reads on the ids' law rests on that law (`restsOn`): the premise
    is reported wherever the share is read. -/
theorem restsOn_law {c : Cert} {op : Nat} {g : GOp} {e : Exp} (pass : Pass) (claims : List String)
    (hg : c.ops[op]? = some g) (h : c.lookupShare g = some (e, true)) :
    (Generated.lookupRows, Generated.uniformIdGrowth) ∈ restsOn c op pass claims := by
  simp [restsOn, hg, h]

theorem callFields_readShare (c : Cert) (g : GOp) (call : Call) (factor aa : String) {e : Exp}
    (h : c.readShare g = some e) :
    Protocol.lookupField (callFields c g call factor aa) "read_share" = some e.toStr := by
  simp [callFields, h, Protocol.lookupField]

/-- A replayed call counts its read share undecided (`Own.readShare`, `Var.decided`) exactly where the core decides
    it, and then reads the core's. -/
theorem fieldsOf_readShare (c : Cert) (k : Nat) (call : Call) (g : GOp) (f : Protocol.Fields) (own : Own)
    (h : fieldsOf c k call = .ok (g, f, own)) :
    own.readShare = (c.readShare g).isSome ∧
      ∀ e, c.readShare g = some e → Protocol.lookupField f "read_share" = some e.toStr := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp only [reduceCtorEq] at h)
    | (cases h; exact ⟨rfl, fun e he => callFields_readShare c g call _ _ he⟩)

end TensorEngine.Core.Cert
