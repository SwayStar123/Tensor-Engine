/- Typing implies the index maps are well-behaved: when `Ix.outExts` accepts an instruction (or a chain of them, a
   node's `ix` body) and its per-build premises hold, every output coordinate reads an in-bounds coordinate of an
   operand or is a padding fill. The chain's stages come from `Ix.type` through `type_outExts`, so the theorem covers
   typed nodes. `Core/AxesEval.lean` is what `axes.eval` runs. -/
import TensorEngine.Core.AxesEval
import TensorEngine.Proofs.Core.Axes
import TensorEngine.Proofs.Core.Ix

namespace TensorEngine.Core.Ix

open TensorEngine.Core.Ext TensorEngine.Core.Axes

/-- The per-build premises an instruction's index map needs beyond `Ix.outExts`: a reshape's equal products, a
    gather's index count and range, a tile's positive axis, a concatenation's nonnegative extents. -/
def Sound (ρ : String → Int) (ids : List Nat) : Ix → List (List Ext) → Prop
  | .radix outs, [xs] => (dom ρ outs).prod = (dom ρ xs).prod
  | .gat a n, [xs] => ids.length = (n.eval ρ).toNat ∧ ∀ d ∈ ids, d < (dom ρ xs).getD a 0
  | .mod a _ _, [xs] => 0 < (dom ρ xs).getD a 0
  | .cat _, ins => ∀ xs ∈ ins, ∀ e ∈ xs, 0 ≤ e.eval ρ
  | _, _ => True

/-- Coordinate `c` of an instruction's output reads an in-bounds coordinate of an operand, or is a fill (only `aff` fills). -/
def ReadsIn (ρ : String → Int) (ids : List Nat) (i : Ix) (ds : List (List Nat)) (c : List Nat) : Prop :=
  (∃ k c', Ix.eval ρ ids i ds c = some (k, c') ∧ ∃ d, ds[k]? = some d ∧ Box d c') ∨
    (Ix.eval ρ ids i ds c = none ∧ ∃ a w, i = .aff a w)

theorem ix_reads {ρ : String → Int} {ids : List Nat} {i : Ix} {ins : List (List Ext)} {ys : List Ext}
    (h : Ix.outExts i ins = some ys) (hs : Sound ρ ids i ins) {c : List Nat} (hc : Box (dom ρ ys) c) :
    ReadsIn ρ ids i (ins.map (dom ρ)) c := by
  cases i with
  | perm π =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> try (simp [Ix.outExts] at h; done)
    obtain ⟨hp, hd⟩ := outExts_perm (ρ := ρ) h
    rw [hd] at hc
    obtain ⟨⟨k, c'⟩, ht, h0, hb⟩ := (perm_bijective ρ ids π (dom ρ xs) hp).maps c hc
    simp only at h0
    subst h0
    exact Or.inl ⟨0, c', ht, _, rfl, hb⟩
  | bc a e =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> try (simp [Ix.outExts] at h; done)
    obtain ⟨e₁, e₃, rfl, hx, hy⟩ := outExts_bc (ρ := ρ) h
    rw [hy] at hc
    obtain ⟨c₁, c₂, rfl, h₁, h₂⟩ := hc.split
    obtain ⟨k, c₃, -, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    obtain ⟨he, hb⟩ := bc_reads (ρ := ρ) (ids := ids) (e := e) (k := k) h₁ h₃
    refine Or.inl ⟨0, c₁ ++ c₃, ?_, dom ρ xs, rfl, ?_⟩
    · show Ix.eval ρ ids (.bc e₁.length e) [dom ρ xs] _ = _
      rw [hx]; exact he
    · rw [hx]; exact hb
  | drop a =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> try (simp [Ix.outExts] at h; done)
    obtain ⟨e₁, e₃, rfl, hx, hy⟩ := outExts_drop (ρ := ρ) h
    rw [hy] at hc
    obtain ⟨⟨k, c'⟩, ht, h0, hb⟩ := (drop_bijective ρ ids e₁ e₃).maps c hc
    simp only at h0
    subst h0
    refine Or.inl ⟨0, c', ?_, _, rfl, ?_⟩
    · show Ix.eval ρ ids (.drop e₁.length) [dom ρ xs] c = _
      rw [hx]; exact ht
    · rw [hx]; exact hb
  | radix outs =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> try (simp [Ix.outExts] at h; done)
    simp only [Ix.outExts, Option.some.injEq] at h
    subst h
    obtain ⟨⟨k, c'⟩, ht, h0, hb⟩ := (radix_bijective ρ ids outs (dom ρ xs) hs).maps c hc
    simp only at h0
    subst h0
    exact Or.inl ⟨0, c', ht, _, rfl, hb⟩
  | aff a w =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> try (simp [Ix.outExts] at h; done)
    obtain ⟨-, e₁, v, e₃, vE, rfl, -, hx, -, hy⟩ := outExts_aff (ρ := ρ) h
    rw [hy] at hc
    obtain ⟨c₁, c₂, rfl, h₁, h₂⟩ := hc.split
    obtain ⟨o, c₂', -, h₂', rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    obtain ⟨t, c₃, -, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂'
    have hw := (aff_reads (ρ := ρ) (ids := ids) w (v := v) (o := o) (t := t) h₁ h₃).2
    show ReadsIn ρ ids (.aff e₁.length w) [dom ρ xs] _
    rw [hx]
    cases he : Ix.eval ρ ids (.aff e₁.length w) [e₁ ++ v :: e₃] (c₁ ++ o :: t :: c₃) with
    | none => exact Or.inr ⟨he, _, _, rfl⟩
    | some r =>
      obtain ⟨h0, hb⟩ := hw r he
      obtain ⟨k, c'⟩ := r
      simp only at h0
      subst h0
      exact Or.inl ⟨0, c', he, _, rfl, hb⟩
  | mod a n s =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> try (simp [Ix.outExts] at h; done)
    obtain ⟨e₁, v, e₃, rfl, hx, hy⟩ := outExts_set (ρ := ρ) (Or.inl h)
    rw [hy] at hc
    obtain ⟨c₁, c₂, rfl, h₁, h₂⟩ := hc.split
    obtain ⟨k, c₃, -, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₂
    have hv : 0 < v := by
      have := hs
      simp only [Sound, hx, getD_at (rfl : e₁.length = e₁.length)] at this
      exact this
    obtain ⟨x, he, hb⟩ := mod_reads (ρ := ρ) (ids := ids) (n := n) (s := s) (k := k) hv h₁ h₃
    refine Or.inl ⟨0, x, ?_, _, rfl, ?_⟩
    · show Ix.eval ρ ids (.mod e₁.length n s) [dom ρ xs] _ = _
      rw [hx]; exact he
    · rw [hx]; exact hb
  | gat a n =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> try (simp [Ix.outExts] at h; done)
    obtain ⟨e₁, v, e₃, rfl, hx, hy⟩ := outExts_set (ρ := ρ) (n := n) (s := 0) (Or.inr h)
    rw [hy] at hc
    obtain ⟨c₁, c₂, rfl, h₁, h₃'⟩ := hc.split
    obtain ⟨k, c₃, hk, h₃, rfl⟩ := List.forall₂_cons_right_iff.1 h₃'
    have hs' := hs
    simp only [Sound, hx, getD_at (rfl : e₁.length = e₁.length)] at hs'
    obtain ⟨hn, hids⟩ := hs'
    obtain ⟨he, hb⟩ := gat_reads (ρ := ρ) (ids := ids) (n := ids.length) (v := v) (k := k) hids rfl h₁ h₃ (by omega)
    refine Or.inl ⟨0, c₁ ++ ids.getD k 0 :: c₃, ?_, dom ρ xs, rfl, ?_⟩
    · show Ix.eval ρ ids (.gat e₁.length n) [dom ρ xs] _ = _
      rw [hx]; exact he
    · rw [hx]; exact hb
  | cat a =>
    obtain ⟨e₁, e₃, ns, rfl, hx, hy⟩ := outExts_cat (ρ := ρ) hs h
    rw [hy] at hc
    obtain ⟨⟨k, c'⟩, ht, hk, hb⟩ := (cat_bijective ρ ids e₁ e₃ ns).maps c hc
    refine Or.inl ⟨k, c', ?_, _, ?_, hb⟩
    · rw [hx]; exact ht
    · rw [hx]; simp [List.getElem?_eq_getElem hk]

/-- The stages of a chain link: each stage's operand extents are the previous stage's output, up to the build. -/
inductive Chain (ρ : String → Int) : List Stage → List (List Nat) → List Nat → Prop
  | nil (xs : List Nat) : Chain ρ [] [xs] xs
  | cons (i : Ix) (ins : List (List Ext)) (ys : List Ext) (rest : List Stage) (out : List Nat) :
      Ix.outExts i ins = some ys → Chain ρ rest [dom ρ ys] out → Chain ρ ((i, ins) :: rest) (ins.map (dom ρ)) out

/-- Every output coordinate of a chain of typed instructions reads an in-bounds coordinate of an operand, or is a
    padding fill, when each stage's premises (`Sound`) hold. -/
theorem chain_reads {ρ : String → Int} {ids : List Nat} {stages : List Stage} {inp : List (List Nat)} {out : List Nat}
    (hc : Chain ρ stages inp out) (hs : ∀ s ∈ stages, Sound ρ ids s.1 s.2) {c : List Nat} (hb : Box out c) :
    (∃ k c', evalStages ρ ids stages c = some (k, c') ∧ ∃ d, inp[k]? = some d ∧ Box d c') ∨
      (evalStages ρ ids stages c = none ∧ ∃ s ∈ stages, ∃ a w, s.1 = .aff a w) := by
  induction hc with
  | nil xs => exact Or.inl ⟨0, c, rfl, xs, rfl, hb⟩
  | cons i ins ys rest out ho _ ih =>
    have hs' : ∀ s ∈ rest, Sound ρ ids s.1 s.2 := fun s hm => hs s (List.mem_cons_of_mem _ hm)
    rcases ih hs' hb with ⟨k, c', he, d, hd, hbd⟩ | ⟨he, s, hm, hf⟩
    · have hk : k = 0 := by
        rcases k with _ | k
        · rfl
        · simp at hd
      subst hk
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hd
      subst hd
      rcases ix_reads ho (hs (i, ins) (List.mem_cons_self ..)) hbd with ⟨k', c'', hev, d', hd', hb'⟩ | ⟨hev, hf⟩
      · exact Or.inl ⟨k', c'', by simp [evalStages, he, hev], d', hd', hb'⟩
      · exact Or.inr ⟨by simp [evalStages, he, hev], (i, ins), List.mem_cons_self .., hf⟩
    · exact Or.inr ⟨by simp [evalStages, he], s, List.mem_cons_of_mem _ hm, hf⟩

/-- The executable stages (`chainStages`, what `axes.eval` runs) form a chain over the operands' and output's
    extents at any build. -/
theorem chainStages_chain {ρ : String → Int} {is : List Ix} {ins : List (List Ext)} {stages : List Stage}
    {out : List Ext} (h : chainStages is ins = some (stages, out)) :
    Chain ρ stages (ins.map (dom ρ)) (dom ρ out) := by
  induction is generalizing ins stages with
  | nil =>
    rcases ins with _ | ⟨xs, _ | ⟨y, r⟩⟩ <;> simp [chainStages] at h
    obtain ⟨rfl, rfl⟩ := h
    exact Chain.nil _
  | cons i is ih =>
    simp only [chainStages] at h
    cases ho : Ix.outExts i ins with
    | none => simp [ho] at h
    | some ys =>
      cases hc : chainStages is [ys] with
      | none => simp [ho, hc] at h
      | some r =>
        obtain ⟨st, o⟩ := r
        simp only [ho, hc, Option.bind_some, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact Chain.cons i ins ys st _ ho (ih hc)

theorem dom_eq (ρ : String → Int) (es : List Ext) : dom ρ es = (es.map (·.eval ρ)).map Int.toNat := by
  simp [dom, List.map_map, Function.comp_def]

/-- The stages of a typed chain: `Ix.type` instruction by instruction, each stage's operand extents the slot extents. -/
def typeStages (site : Nat) (builds : List (String → Int)) : List Ix → List Ty → Option (List Stage × Ty)
  | [], [τ] => some ([], τ)
  | [], _ => none
  | i :: is, τs => (Ix.type site builds i τs).bind fun τ =>
    (typeStages site builds is [τ]).map fun (st, τ') => ((i, τs.map (·.map slotExt)) :: st, τ')

/-- `typeStages` types a node's `ix` body as `AxesApi.body` does: the fold of `Ix.type` over the instructions. -/
theorem typeStages_fold {site : Nat} {builds : List (String → Int)} (is : List Ix) (τ₀ : Ty) :
    (typeStages site builds is [τ₀]).map (·.2) = is.foldlM (fun τ i => Ix.type site builds i [τ]) τ₀ := by
  induction is generalizing τ₀ with
  | nil => rfl
  | cons i is ih =>
    simp only [typeStages, List.foldlM]
    cases Ix.type site builds i [τ₀] with
    | none => rfl
    | some τ =>
      change _ = List.foldlM (fun τ i => Ix.type site builds i [τ]) τ is
      rw [← ih τ]
      simp only [Option.bind_some]
      cases typeStages site builds is [τ] <;> rfl

/-- Typed nodes: a chain typed by `Ix.type` (a reshape's inferred `-1` output excluded) has, at every build in `builds`,
    the stages' chain over the operand's and output's slot extents. -/
theorem typeStages_chain {site : Nat} {builds : List (String → Int)} {is : List Ix} {τs : List Ty}
    {stages : List Stage} {τ : Ty} (h : typeStages site builds is τs = some (stages, τ))
    (hn : ∀ i ∈ is, ∀ outs, i = .radix outs → Ext.lit (-1) ∉ outs) {ρ : String → Int} (hρ : ρ ∈ builds) :
    Chain ρ stages (τs.map fun t => dom ρ (t.map slotExt)) (dom ρ (τ.map slotExt)) := by
  induction is generalizing τs stages with
  | nil =>
    rcases τs with _ | ⟨x, _ | ⟨y, r⟩⟩ <;> simp [typeStages] at h
    obtain ⟨rfl, rfl⟩ := h
    exact Chain.nil _
  | cons i is ih =>
    simp only [typeStages] at h
    cases ht : Ix.type site builds i τs with
    | none => simp [ht] at h
    | some τ₁ =>
      cases hr : typeStages site builds is [τ₁] with
      | none => simp [ht, hr] at h
      | some r =>
        obtain ⟨st, o⟩ := r
        simp only [ht, hr, Option.bind_some, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        obtain ⟨es, he, hev⟩ := type_outExts ht (hn i (List.mem_cons_self ..))
        have hd : dom ρ (τ₁.map slotExt) = dom ρ es := by rw [dom_eq, dom_eq, hev ρ hρ]
        have := Chain.cons i (τs.map (·.map slotExt)) es st _ he
          (by rw [← hd]; exact ih hr fun j hj => hn j (List.mem_cons_of_mem _ hj))
        simpa [List.map_map, Function.comp_def] using this

/-- Typing implies the index map: every output coordinate of a typed `ix` body reads an in-bounds coordinate of its
    operand or is a padding fill, at every build whose stages' premises hold. -/
theorem typed_reads {site : Nat} {builds : List (String → Int)} {is : List Ix} {τ₀ τ : Ty} {stages : List Stage}
    (h : typeStages site builds is [τ₀] = some (stages, τ))
    (hn : ∀ i ∈ is, ∀ outs, i = .radix outs → Ext.lit (-1) ∉ outs) {ρ : String → Int} (hρ : ρ ∈ builds)
    {ids : List Nat} (hs : ∀ s ∈ stages, Sound ρ ids s.1 s.2) {c : List Nat} (hb : Box (dom ρ (τ.map slotExt)) c) :
    (∃ c', (evalStages ρ ids stages c).map (·.2) = some c' ∧ Box (dom ρ (τ₀.map slotExt)) c') ∨
      (evalStages ρ ids stages c = none ∧ ∃ s ∈ stages, ∃ a w, s.1 = .aff a w) := by
  rcases chain_reads (typeStages_chain h hn hρ) hs hb with ⟨k, c', he, d, hd, hbd⟩ | h'
  · have hk : k = 0 := by
      rcases k with _ | k
      · rfl
      · simp at hd
    subst hk
    simp only [List.map_cons, List.map_nil, List.getElem?_cons_zero, Option.some.injEq] at hd
    subst hd
    exact Or.inl ⟨c', by simp [he], hbd⟩
  · exact Or.inr h'

end TensorEngine.Core.Ix
