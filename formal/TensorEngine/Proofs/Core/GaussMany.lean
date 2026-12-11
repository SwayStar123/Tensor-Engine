import TensorEngine.Proofs.Core.Gauss

/-! The several-slot Gaussian expectation (`Core/Gauss.lean`, `expectMany`, the core's `quad` op) answers, slot by slot,
what `expect` answers for that slot alone (`expectMany_get`), so `expect_sound` covers it (`expectMany_sound`). -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Core.Interval

lemma outs_get {α : Type} {o : Ops α} {p : List Instr} {ks : List ℕ} {As : List α} (h : o.outs p ks = some As) :
    As.length = ks.length ∧ ∀ i (hi : i < ks.length) (hA : i < As.length), o.outs p [ks[i]] = some [As[i]] := by
  obtain ⟨st, hst, rfl⟩ := Option.map_eq_some_iff.mp h
  exact ⟨by simp, fun i hi hA => by simp [Ops.outs, hst]⟩

lemma outs_none {α : Type} {o : Ops α} {p : List Instr} {ks : List ℕ} (h : o.outs p ks = none) (k : ℕ) :
    o.outs p [k] = none := by
  simp only [Ops.outs, Option.map_eq_none_iff] at h ⊢
  exact h

lemma outs_some {α : Type} {o : Ops α} {p : List Instr} {k : ℕ} {A : List α} (h : o.outs p [k] = some A)
    (ks : List ℕ) : ∃ As, o.outs p ks = some As := by
  cases hks : o.outs p ks with
  | none => simp [outs_none hks k] at h
  | some As => exact ⟨As, rfl⟩

lemma densAts_get {box : List Ival} {p : List Instr} {ks : List ℕ} {X : Ival} {Ds : List Ival}
    (h : densAts box p ks X = some Ds) :
    Ds.length = ks.length ∧ ∀ i (hi : i < ks.length) (hD : i < Ds.length), densAt box p ks[i] X = some Ds[i] := by
  unfold densAts at h
  split at h
  · rename_i As B hA hB
    obtain rfl := Option.some_inj.mp h
    obtain ⟨hl, hi⟩ := outs_get hA
    exact ⟨by simp [hl], fun i h₁ h₂ => by simp [densAt, hi i h₁ (by simpa using h₂), hB]⟩
  · exact absurd h (by simp)

lemma densAts_none {box : List Ival} {p : List Instr} {ks : List ℕ} {X : Ival} (h : densAts box p ks X = none)
    (k : ℕ) : densAt box p k X = none := by
  unfold densAt
  split
  · rename_i A B hA hB
    obtain ⟨As, hAs⟩ := outs_some hA ks
    simp [densAts, hAs, hB] at h
  · rfl

lemma densJets_get {box : List Ival} {p : List Instr} {ks : List ℕ} {X : Ival} {Cs : List IJ}
    (h : densJets box p ks X = some Cs) :
    Cs.length = ks.length ∧ ∀ i (hi : i < ks.length) (hC : i < Cs.length), densJet box p ks[i] X = some Cs[i] := by
  unfold densJets at h
  split at h
  · rename_i As B hA hB
    obtain rfl := Option.some_inj.mp h
    obtain ⟨hl, hi⟩ := outs_get hA
    exact ⟨by simp [hl], fun i h₁ h₂ => by simp [densJet, hi i h₁ (by simpa using h₂), hB]⟩
  · exact absurd h (by simp)

lemma densJets_none {box : List Ival} {p : List Instr} {ks : List ℕ} {X : Ival} (h : densJets box p ks X = none)
    (k : ℕ) : densJet box p k X = none := by
  unfold densJet
  split
  · rename_i A B hA hB
    obtain ⟨As, hAs⟩ := outs_some hA ks
    simp [densJets, hAs, hB] at h
  · rfl

lemma cellIntMany_get {G : ℕ} {box : List Ival} {p : List Instr} {ks : List ℕ} {a b : ℤ} {Is : List Ival}
    (h : cellIntMany G box p ks a b = some Is) :
    Is.length = ks.length ∧ ∀ i (hi : i < ks.length) (hI : i < Is.length), cellInt G box p ks[i] a b = some Is[i] := by
  simp only [cellIntMany] at h
  split at h
  · rename_i Cs hC
    obtain ⟨hCl, hCi⟩ := densJets_get hC
    split at h
    · rename_i Vs hV
      obtain ⟨hVl, hVi⟩ := densAts_get hV
      obtain rfl := Option.some_inj.mp h
      refine ⟨by simp [hCl, hVl], fun i hi hI => ?_⟩
      simp [cellInt, hCi i hi (by omega), hVi i hi (by omega)]
    · rename_i hV
      obtain rfl := Option.some_inj.mp h
      refine ⟨by simp [hCl], fun i hi hI => ?_⟩
      simp [cellInt, hCi i hi (by omega), densAts_none hV]
  · rename_i hC
    obtain ⟨Ds, hD, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨hDl, hDi⟩ := densAts_get hD
    refine ⟨by simp [hDl], fun i hi hI => ?_⟩
    simp [cellInt, densJets_none hC, hDi i hi (by simpa using hI)]

lemma cellsIntMany_get {G : ℕ} {box : List Ival} {p : List Instr} {ks : List ℕ} :
    ∀ (pts : List ℤ) (a : ℤ) (accs : List Ival) {Ss : List Ival}, cellsIntMany G box p ks accs a pts = .ok Ss →
      accs.length = ks.length → Ss.length = ks.length ∧ ∀ i (hi : i < ks.length) (ha : i < accs.length)
        (hS : i < Ss.length), cellsInt G box p ks[i] accs[i] a pts = .ok Ss[i]
  | [], a, accs, Ss, h, hl => by
    obtain rfl : accs = Ss := by simpa [cellsIntMany] using h
    exact ⟨hl, fun i _ _ _ => rfl⟩
  | b :: pts, a, accs, Ss, h, hl => by
    simp only [cellsIntMany] at h
    split_ifs at h with hab
    split at h
    · rename_i Is hI
      obtain ⟨hIl, hIi⟩ := cellIntMany_get hI
      obtain ⟨hSl, hSi⟩ := cellsIntMany_get pts b _ h (by simp [hl, hIl])
      refine ⟨hSl, fun i hi ha hS => ?_⟩
      have e := hSi i hi (by simp [hl, hIl, hi]) hS
      simp only [List.getElem_zipWith] at e
      simp [cellsInt, hab, hIi i hi (by omega), e]
    · exact absurd h (by simp)

lemma mapM_get {α β : Type} {f : α → Except String β} :
    ∀ {l : List α} {ts : List β}, l.mapM f = .ok ts →
      ts.length = l.length ∧ ∀ i (hi : i < l.length) (ht : i < ts.length), f l[i] = .ok ts[i]
  | [], ts, h => by
    obtain rfl : [] = ts := by simpa [pure, Except.pure] using h
    exact ⟨rfl, fun i hi => absurd hi (by simp)⟩
  | x :: l, ts, h => by
    cases hx : f x with
    | error e => simp [List.mapM_cons, hx, bind, Except.bind] at h
    | ok t =>
      cases hl : l.mapM f with
      | error e => simp [List.mapM_cons, hx, hl, bind, Except.bind] at h
      | ok us =>
        simp only [List.mapM_cons, hx, hl, bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        obtain ⟨hul, hui⟩ := mapM_get hl
        refine ⟨by simp [hul], fun i hi ht => ?_⟩
        cases i with
        | zero => simpa using hx
        | succ i => simpa using hui i (by simpa using hi) (by simpa using ht)

lemma tailsOf_ok {G : ℕ} {a z : ℤ} {g : Grow} {t : ℕ} (h : tailsOf G a z g = .ok t) :
    ∃ M mu c e l r, g = ⟨some (M, mu), c, e⟩ ∧ tailUp G M mu (-a) = some l ∧ tailUp G M mu z = some r ∧
      t = l + r := by
  unfold tailsOf at h
  split at h
  · rename_i M mu c e
    split at h
    · rename_i l r hl hr
      exact ⟨M, mu, c, e, l, r, rfl, hl, hr, (Except.ok.inj h).symm⟩
    · exact absurd h (by simp)
  · exact absurd h (by simp)

/-- **The several-slot expectation answers each slot as `expect` does for it alone.** -/
theorem expectMany_get {p : List Instr} {ks : List ℕ} {box : List Ival} {G : ℕ} {pts : List ℤ} {Is : List Ival}
    (h : expectMany p ks box G pts = .ok Is) :
    Is.length = ks.length ∧ ∀ i (hi : i < ks.length) (hI : i < Is.length), expect p ks[i] box G pts = .ok Is[i] := by
  unfold expectMany at h
  split_ifs at h with hG
  obtain ⟨a, b, rest, rfl⟩ : ∃ a b rest, pts = a :: b :: rest := by
    rcases pts with _ | ⟨a, _ | ⟨b, rest⟩⟩ <;> simp_all
  simp only at h
  split_ifs at h with hz
  split at h
  · rename_i Gs hGs
    obtain ⟨hGl, hGi⟩ := outs_get hGs
    cases hts : Gs.mapM (tailsOf G a (rest.getLastD b)) with
    | error e =>
      rw [hts] at h
      exact absurd h (by simp [bind, Except.bind])
    | ok ts =>
      obtain ⟨htl, hti⟩ := mapM_get hts
      cases hSs : cellsIntMany G box p ks (ks.map fun _ => Ival.zero) a (b :: rest) with
      | error e =>
        rw [hts, hSs] at h
        exact absurd h (by simp [bind, Except.bind])
      | ok Ss =>
        obtain ⟨hSl, hSi⟩ := cellsIntMany_get (b :: rest) a _ hSs (by simp)
        rw [hts, hSs] at h
        simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq] at h
        subst h
        refine ⟨by simp [hSl, htl, hGl], fun i hi hI => ?_⟩
        obtain ⟨M, mu, c, e, l, r, hg, hl, hr, ht⟩ := tailsOf_ok (hti i (by omega) (by simp_all))
        have ho := hGi i hi (by omega)
        rw [hg] at ho
        have hc := hSi i hi (by simpa using hi) (by simp_all)
        simp only [List.getElem_map] at hc
        rw [List.getLastD_eq_getLast?] at hz ho hr
        simp [expect, hG, hz, ho, hl, hr, hc, Except.map, ht]
  · exact absurd h (by simp)

/-- **The several-slot Gaussian expectation is sound**: each `ok` enclosure holds E g(Z) of its slot for every
parameter in the box, and that slot is integrable. -/
theorem expectMany_sound {p : List Instr} {ks : List ℕ} {box : List Ival} {G : ℕ} {pts : List ℤ} {Is : List Ival}
    (h : expectMany p ks box G pts = .ok Is) {ρ : ℕ → ℝ} (hρ : InBox box ρ) :
    Is.length = ks.length ∧ ∀ i (hi : i < ks.length) (hI : i < Is.length),
      Integrable (denote p ks[i] ρ) (gaussianReal 0 1) ∧ Is[i].Mem (∫ z, denote p ks[i] ρ z ∂(gaussianReal 0 1)) :=
  ⟨(expectMany_get h).1, fun i hi hI => expect_sound ((expectMany_get h).2 i hi hI) hρ⟩

end TensorEngine.Core.Interval
