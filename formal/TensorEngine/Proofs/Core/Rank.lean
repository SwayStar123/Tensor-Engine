/- The update-rank decision (`Core/Rank.lean`). Proved: `Desc.rank` agrees with the table `RankSpec` and is its only
   reading (`rank_sound`, `RankSpec.deterministic`). Two readings take a fact as premise: no rank for an update that is
   not flat, from the rule model's own `updateGainsPart`, which reads none there (`rank_unread`), and rank one for a
   rank-one gradient's flat balanced step (`balanced_diagonal_step_rank_at_most_gradient_rank`). An orthogonalised or
   SOAP flat step's rank is its descriptor's cap, which carries no fact: it rests on the stated rank premises the
   transforms' `assumes` lists (`FULL_RANK_GRADIENT`, `CAPPED_RANK_GRADIENT`, `RANK_READING`). A certificate's replay
   reads the decided rank for a parameter whose `xf` rank is not exact, whatever its `ur` entries say. -/
import TensorEngine.Proofs.Core.Structure

namespace TensorEngine.Core.Structure

open TensorEngine.Rules

/-- The rule model reads no rank off an update that is not flat. -/
theorem rank_unread (fi fo : Exp) (how : String) (pos : Exp) (r : Option RankSetting) (part : String)
    (h : how ≠ "flat") : updateGainsPart fi fo how pos r part = updateGainsPart fi fo how pos Option.none part := by
  have hb : (how == "flat") = false := by simpa using h
  simp only [updateGainsPart, updateGains, hb]
  rfl

/-- The rank table: an update of a structure other than flat has none, the rule model's gain reading none there; a
    flat orthogonalised or two-sided SOAP step has its cap, the transform's declared or read R (stated premises, no
    fact); a rank-one gradient's flat balanced step has rank one, under the fact that the step's rank is at most the
    gradient's. -/
inductive RankSpec : Desc → Cap → Prop
  | unread (d : Desc) (k : Kind) : Spec d k → k ≠ .flat →
      (∀ fi fo pos r part, updateGainsPart fi fo k.str pos r part = updateGainsPart fi fo k.str pos Option.none part) →
      RankSpec d .none
  | spectral (c : Cap) : Spec (.spectral c) .flat → RankSpec (.spectral c) c
  | rotated (sl sr : Rat) (b : Bool) (c : Cap) : Spec (.rotated true true sl sr b c) .flat →
      RankSpec (.rotated true true sl sr b c) c
  /-- Under the stated rank-one premise: the step has rank at most the gradient's, one. -/
  | balanced (n : Nat) : Spec (.balanced true n) .flat → balanced_diagonal_step_rank_at_most_gradient_rank →
      RankSpec (.balanced true n) Cap.one

theorem Kind.str_flat {k : Kind} (h : k ≠ .flat) : k.str ≠ "flat" := by
  cases k <;> simp_all [Kind.str]

theorem Desc.rank_sound (d : Desc) : RankSpec d d.rank := by
  have hs := Desc.decide_sound d
  by_cases hf : d.decide = .flat
  · have hr : d.rank = d.cap := by simp [Desc.rank, hf]
    rw [hr]
    rw [hf] at hs
    cases d with
    | plain | elementwise => simp [Desc.decide] at hf
    | spectral c => exact .spectral c hs
    | rotated l r sl sr b c =>
      have hrf : rotatedFlat l r c = true := by
        by_contra hn
        have hn' : rotatedFlat l r c = false := by simpa using hn
        cases ho : ownEigenbases l r sl sr b <;> simp [Desc.decide, hn', ho] at hf
      simp only [rotatedFlat, Bool.and_eq_true, bne_iff_ne] at hrf
      obtain ⟨⟨rfl, rfl⟩, _⟩ := hrf
      exact .rotated sl sr b c hs
    | balanced one n =>
      cases one
      · simp [Desc.decide] at hf
      · exact .balanced n hs balanced_diagonal_step_rank_at_most_gradient_rank_holds
  · have hr : d.rank = .none := by simp [Desc.rank, hf]
    rw [hr]
    exact .unread d d.decide hs hf fun fi fo pos r part => rank_unread fi fo _ pos r part (Kind.str_flat hf)

/-- `RankSpec` relates a descriptor to one rank only, `rank`'s. -/
theorem RankSpec.deterministic {d : Desc} {c : Cap} (h : RankSpec d c) : d.rank = c := by
  cases h with
  | unread d k hs hk _ => simp [Desc.rank, Spec.deterministic hs, hk]
  | spectral c hs => simp [Desc.rank, Spec.deterministic hs, Desc.cap]
  | rotated sl sr b c hs => simp [Desc.rank, Spec.deterministic hs, Desc.cap]
  | balanced n hs _ => simp [Desc.rank, Spec.deterministic hs, Desc.cap]

end TensorEngine.Core.Structure

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- Under `withRanks` (the assumptions `replay` reads), a parameter whose rank the core decides, from its descriptor
    `d`, reads `d`'s rank on the certificate's ray (none: no rank), whatever its `ur` entries say. -/
theorem rankOf_withRanks (c : Cert) (op : OpInfo) (a : Assumptions) (n : String) (d : Structure.Desc)
    (hp : op.paramName = some n) (hs : op.selects = false) (hx : c.xfOf n = some d) (he : d.rank ≠ .exact) :
    rankOf op (c.withRanks a) = pure (d.rank.setting c.weights c.axis) := by
  have hc : c.coreRank n = true := by simp [Cert.coreRank, hx, he]
  have hfx := hx
  simp only [Cert.xfOf, Option.map_eq_some_iff] at hfx
  obtain ⟨x, hfind, rfl⟩ := hfx
  have hmem : x ∈ c.xfs := List.mem_reverse.1 (List.mem_of_find?_eq_some hfind)
  have hxn : x.1 = n := by simpa using List.find?_some hfind
  let f := fun (m : String × Structure.Desc) => if c.coreRank m.1 then
    ((c.xfOf m.1).bind (·.rank.setting c.weights c.axis)).map (m.1, ·) else Option.none
  -- every entry the xf lines give `n` is `n`'s setting
  have hentry : ∀ y ∈ c.xfs.filterMap f, y.1 = n → some y.2 = x.2.rank.setting c.weights c.axis := by
    intro y hy hyn
    obtain ⟨m, _, hm⟩ := List.mem_filterMap.1 hy
    simp only [f] at hm
    split at hm
    · obtain ⟨s, hs', rfl⟩ := Option.map_eq_some_iff.1 hm
      subst hyn
      simpa [hx] using hs'.symm
    · cases hm
  have hfilt : ((a.updateRanks.filter (!c.coreRank ·.1)).reverse.find? (·.1 == n)) = Option.none := by
    rw [List.find?_eq_none]
    intro y hy
    have := (List.mem_filter.1 (List.mem_reverse.1 hy)).2
    intro hyn
    simp only [beq_iff_eq] at hyn
    simp [hyn, hc] at this
  have key : ((c.withRanks a).updateRanks.reverse.find? (·.1 == n)).map (·.2) =
      x.2.rank.setting c.weights c.axis := by
    simp only [Cert.withRanks, List.reverse_append, List.find?_append, hfilt, Option.or_none]
    show (((c.xfs.filterMap f).reverse.find? (·.1 == n))).map (·.2) = _
    cases hset : x.2.rank.setting c.weights c.axis with
    | none =>
      rw [Option.map_eq_none_iff, List.find?_eq_none]
      intro y hy hyn
      have := hentry y (List.mem_reverse.1 hy) (by simpa using hyn)
      rw [hset] at this
      cases this
    | some s =>
      have hin : (n, s) ∈ c.xfs.filterMap f := by
        refine List.mem_filterMap.2 ⟨x, hmem, ?_⟩
        simp [f, hxn, hc, hx, hset]
      obtain ⟨y, hy⟩ := Option.isSome_iff_exists.1
        ((List.find?_isSome (p := fun z : String × RankSetting => z.1 == n)).2
          ⟨(n, s), List.mem_reverse.2 hin, by simp⟩)
      have hyn : y.1 = n := by simpa using List.find?_some hy
      have := hentry y (List.mem_reverse.1 (List.mem_of_find?_eq_some hy)) hyn
      rw [hset] at this
      rw [hy]
      simpa using this
  simp [rankOf, hp, hs, need, key]

/-- A replayed call's own entries mark its parameter's rank the core's exactly where `coreRank` holds. -/
theorem fieldsOf_rank (c : Cert) (k : Nat) (call : Call) (g : GOp) (f : Protocol.Fields) (own : Own)
    (h : fieldsOf c k call = .ok (g, f, own)) : own.rank = c.coreRank (Protocol.str f "pname" "_") := by
  unfold fieldsOf at h
  simp only [bind, Except.bind, pure, Except.pure] at h
  repeat' split at h
  all_goals first
    | (simp only [reduceCtorEq] at h)
    | (cases h; rfl)

/-- An update rank the core decides is no decided read. -/
theorem decided_rank_core (env : Env) (own : Own) (h : own.rank = true) : Var.decided env own .rank = none := by
  simp [Var.decided, h]

end TensorEngine.Core.Cert
