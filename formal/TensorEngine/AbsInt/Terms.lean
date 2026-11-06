/- The algebra of certificate terms: a sum of terms within `termsκ` at the rule's max exponent, weighted terms,
   raising a certificate's exponent, and thresholds. -/
import TensorEngine.AbsInt.Cert
import TensorEngine.Proofs.RuleCheck.RuleRun

namespace TensorEngine.AbsInt

open Rules Exp

variable {A : Finset String} {r : String → ℝ}

/-- A term of a transfer: its exponent, upper and lower constants. -/
abbrev Term := Exp × ℝ × Option ℝ

/-- A certificate's term. -/
def Cert.term (c : Cert) : Term := (c.exp, c.hi, c.lo)

/-- The terms whose exponent is componentwise at least every term's. -/
def termsDom (ts : List Term) : List Term := ts.filter fun t => (ts.map (·.1)).all fun e => e.le t.1

/-- The lower constant of a sum of terms: the sum of the dominant terms' lower constants, `none` if none has one. -/
noncomputable def termsLo (ts : List Term) : Option ℝ :=
  if (termsDom ts).any (·.2.2.isSome) then some ((termsDom ts).map (·.2.2.getD 0)).sum else none

/-- The constants of a sum of terms: the sum of the upper constants, `termsLo`, the threshold `N0`. -/
noncomputable def termsκ (ts : List Term) (N0 : ℝ) : ℝ × Option ℝ × ℝ :=
    ((ts.map (·.2.1)).sum, termsLo ts, N0)


theorem Within.mono_N0 {hi N0 N0' : ℝ} {lo : Option ℝ} {s q : ℝ → ℝ} (h : Within hi lo N0 s q)
    (hN : N0 ≤ N0') :
    Within hi lo N0' s q :=
  ⟨h.1, fun N hN1 hN0 => h.2 N hN1 (hN.trans hN0)⟩

theorem forall₂_exists_left {α β : Type*} {R : α → β → Prop} {l₁ : List α} {l₂ : List β}
    (h : List.Forall₂ R l₁ l₂)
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
    {qz : ℝ → ℝ} (ts : List (Term × (ℝ → ℝ)))
        (hes : List.Forall₂ (fun t e => ∀ z, get t.1.1 z = get e z) ts es)
    (hq : ts.Forall fun t => Within t.1.2.1 t.1.2.2 N0 (fun N => N ^ (2 * val A r t.1.1)) t.2)
    (h0 : ts.Forall fun t => ∀ N : ℝ, 1 ≤ N → N0 ≤ N → 0 ≤ t.2 N)
    (hsum : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → qz N = (ts.map fun t => t.2 N).sum) :
    Within (termsκ (ts.map (·.1)) N0).1 (termsκ (ts.map (·.1)) N0).2.1 N0 (fun N => N ^ (2 * val A r m)) qz := by
  rw [List.forall_iff_forall_mem] at hq h0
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
theorem sum_weighted {d : ℕ} {s β : ℕ → ℝ} {L U : ℝ} (hβ : ∀ j < d, 0 ≤ β j)
    (hs : ∀ j < d, L ≤ s j ∧ s j ≤ U) :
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


/-- `A N^x + B ≤ (A + B) N^e` for `x ≤ e`, `A, B ≥ 0` and `B = 0` or `e ≥ 0` (`N ≥ 1`). -/
theorem add_const_le_rpow {N A B x e : ℝ} (hN : 1 ≤ N) (hxe : x ≤ e) (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hBe : B = 0 ∨ 0 ≤ e) : A * N ^ x + B ≤ (A + B) * N ^ e := by
  have h1 : A * N ^ x ≤ A * N ^ e := mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN hxe) hA
  have h2 : B ≤ B * N ^ e := by
    rcases hBe with rfl | he
    · simp
    · exact le_mul_of_one_le_right hB (Real.one_le_rpow hN he)
  linarith

/-- The max of the certificates' thresholds and `N0` bounds each of them. -/
theorem le_foldr_max (cs : List Cert) (N0 : ℝ) : N0 ≤ cs.foldr (fun (c : Cert) (m : ℝ) => max c.N0 m) N0 ∧
    ∀ c ∈ cs, c.N0 ≤ cs.foldr (fun (c : Cert) (m : ℝ) => max c.N0 m) N0 := by
  induction cs with
  | nil => simp
  | cons c cs ih =>
    simp only [List.foldr_cons, List.mem_cons, forall_eq_or_imp]
    exact ⟨ih.1.trans (le_max_right _ _), le_max_left _ _, fun c' hc' => (ih.2 c' hc').trans (le_max_right _ _)⟩


/-- A bound `m ≤ C N^(2v)` with `m > 0` along the ray beyond some threshold forces `v ≥ 0`. -/
theorem exp_nonneg_of_lower {v C m N0 : ℝ} (hm : 0 < m)
    (h : ∀ N : ℝ, 1 ≤ N → N0 ≤ N → m ≤ C * N ^ (2 * v)) :
    0 ≤ v := by
  by_contra hv
  replace hv := not_le.mp hv
  have hC : 0 < C := by
    have := h (max 1 N0) (le_max_left _ _) (le_max_right _ _)
    have hp : 0 < max 1 N0 ^ (2 * v) := Real.rpow_pos_of_pos (by positivity) _
    by_contra hC
    nlinarith [mul_nonpos_of_nonpos_of_nonneg (not_lt.mp hC) hp.le]
  set T := (m / (2 * C)) ^ (2 * v)⁻¹
  have hT : 0 < T := Real.rpow_pos_of_pos (by positivity) _
  set N := max (max 1 N0) T
  have hNT : N ^ (2 * v) ≤ m / (2 * C) := by
    calc N ^ (2 * v) ≤ T ^ (2 * v) := Real.rpow_le_rpow_of_nonpos hT (le_max_right _ _) (by linarith)
      _ = m / (2 * C) := Real.rpow_inv_rpow (by positivity) (by linarith)
  have := h N ((le_max_left _ _).trans (le_max_left _ _)) ((le_max_right _ _).trans (le_max_left _ _))
  have h2 : C * N ^ (2 * v) ≤ m / 2 := by
    calc C * N ^ (2 * v) ≤ C * (m / (2 * C)) := mul_le_mul_of_nonneg_left hNT hC.le
      _ = m / 2 := by field_simp
  linarith

end TensorEngine.AbsInt
