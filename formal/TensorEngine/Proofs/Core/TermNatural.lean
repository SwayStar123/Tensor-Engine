/- A term natural in a label (`Core/TermNatural.lean`'s `natural`, the decider `TermBind.extentFault` uses to witness a
   fixed label off its literal) computes one program at every extent of it: over ℝ, permuting the label's coordinates
   in everything the environment supplies (inputs, supplied leaves, draws) permutes every node's value
   (`values_natural`, `eval_natural`) and every node's cotangent from a permuted root cotangent (`cotangents_natural`)
   the same way, so the term reads no coordinate of the label as a value and holds no constant specific to one of its
   indices. Its evaluation reads extents only from the environment (`Env.ext`), never a label's `extent` field, so the
   term judged at the witness extent is the term the analyses read at the literal. Not proved here: that the kernel is
   natural too and agrees at the literal (the m → n extrapolation is the class-2 differential trust `TermBind`
   states); size reads in extents and masks on the label are refused syntactically by `natural`, not by this
   equivariance; supplied leaves are free data, permuted here by hypothesis (`natural` admits none along the label
   but the parameter, which the witness redraws). -/
import TensorEngine.Core.TermNatural
import TensorEngine.Proofs.Core.TermEval

open Finset

namespace TensorEngine.Core.Term

/-- `c` with label `l`'s coordinate moved by `σ`. -/
def Coord.permAt (c : Coord) (l : Nat) (σ : Nat → Nat) : Coord := c.set l (σ (c l))

/-- `f` with label `l`'s coordinates permuted by `σ`. -/
def permAlong (l : Nat) (σ : Nat → Nat) (f : Tensor ℝ) : Tensor ℝ := fun c => f (c.permAt l σ)

lemma Coord.permAt_set_ne (c : Coord) {l m : Nat} (σ : Nat → Nat) (k : Nat) (h : m ≠ l) :
    (c.set m k).permAt l σ = (c.permAt l σ).set m k := by
  unfold Coord.permAt
  rw [Coord.set_ne c k (Ne.symm h), Coord.set_comm c h]

lemma Coord.permAt_set_same (c : Coord) (l : Nat) (σ : Nat → Nat) (k : Nat) :
    (c.set l k).permAt l σ = (c.permAt l σ).set l (σ k) := by
  simp [Coord.permAt]

variable (ext : Nat → Nat) {l : Nat} {σ : Equiv.Perm ℕ}

lemma sum_range_perm (hσ : ∀ k, ext l ≤ k → σ k = k) (g : Nat → ℝ) :
    ∑ k ∈ range (ext l), g (σ k) = ∑ k ∈ range (ext l), g k :=
  Equiv.Perm.sum_comp σ _ g fun k hk => mem_range.2 (not_le.1 fun h => hk (hσ k h))

lemma perm_lt (hσ : ∀ k, ext l ≤ k → σ k = k) {k : Nat} (hk : k < ext l) : σ k < ext l := by
  by_contra h
  have h' := hσ _ (not_lt.1 h)
  rw [σ.injective h'] at h
  exact h hk

lemma symm_lt (hσ : ∀ k, ext l ≤ k → σ k = k) {k : Nat} (hk : k < ext l) : σ.symm k < ext l := by
  by_contra h
  have h' := hσ _ (not_lt.1 h)
  rw [Equiv.apply_symm_apply] at h'
  exact h (h' ▸ hk)

lemma boxSum_permAlong (hσ : ∀ k, ext l ≤ k → σ k = k) (ls : List Nat) (f : Tensor ℝ) (c : Coord) :
    boxSum ext ls (permAlong l σ f) c = boxSum ext ls f (c.permAt l σ) := by
  induction ls generalizing c with
  | nil => rfl
  | cons m ls ih =>
    rw [boxSum_cons, boxSum_cons]
    by_cases hm : m = l
    · subst hm
      simp only [ih, Coord.permAt_set_same]
      exact sum_range_perm ext hσ fun k => boxSum ext ls f ((c.permAt m σ).set m k)
    · simp only [ih, Coord.permAt_set_ne c σ _ hm]

lemma boxSum_permAt (hσ : ∀ k, ext l ≤ k → σ k = k) (ls : List Nat) {g f : Tensor ℝ}
    (h : ∀ c, g c = f (c.permAt l σ)) (c : Coord) : boxSum ext ls g c = boxSum ext ls f (c.permAt l σ) :=
  (congrArg (boxSum ext ls · c) (funext h)).trans (boxSum_permAlong ext hσ ls f c)

lemma foldl_max_le {a b : ℝ} {L M : List ℝ} (h : ∀ x ∈ a :: L, x ∈ b :: M) : L.foldl max a ≤ M.foldl max b := by
  have hm : L.foldl max a ∈ b :: M := h _ (by rcases foldl_max_mem L a with e | e <;> simp [e])
  rcases List.mem_cons.1 hm with e | e
  · exact e ▸ (le_foldl_max M b).1
  · exact (le_foldl_max M b).2 _ e

lemma boxMax_permAlong (hσ : ∀ k, ext l ≤ k → σ k = k) (ls : List Nat) (f : Tensor ℝ) (c : Coord) :
    boxMax ext ls (permAlong l σ f) c = boxMax ext ls f (c.permAt l σ) := by
  induction ls generalizing c with
  | nil => rfl
  | cons m ls ih =>
    rw [boxMax_cons, boxMax_cons]
    by_cases hm : m = l
    · subst hm
      simp only [ih, Coord.permAt_set_same]
      set g := fun k => boxMax ext ls f ((c.permAt m σ).set m k)
      show ((List.range (ext m)).map fun k => g (σ k)).foldl max (g (σ 0)) =
        ((List.range (ext m)).map g).foldl max (g 0)
      rcases Nat.eq_zero_or_pos (ext m) with h0 | hpos
      · rw [hσ 0 (by omega)]
        simp [h0]
      · refine le_antisymm (foldl_max_le fun x hx => ?_) (foldl_max_le fun x hx => ?_)
        · simp only [List.mem_cons, List.mem_map, List.mem_range] at hx ⊢
          rcases hx with rfl | ⟨k, hk, rfl⟩
          · exact Or.inr ⟨σ 0, perm_lt ext hσ hpos, rfl⟩
          · exact Or.inr ⟨σ k, perm_lt ext hσ hk, rfl⟩
        · simp only [List.mem_cons, List.mem_map, List.mem_range] at hx ⊢
          rcases hx with rfl | ⟨k, hk, rfl⟩
          · exact Or.inr ⟨σ.symm 0, symm_lt ext hσ hpos, by simp [g]⟩
          · exact Or.inr ⟨σ.symm k, symm_lt ext hσ hk, by simp [g]⟩
    · simp only [ih, Coord.permAt_set_ne c σ _ hm]

lemma foldl_map_comm {β γ : Type} (φ : β → β) (L : List γ) (G G' : Array β → γ → Array β)
    (h : ∀ x ∈ L, ∀ vs, G' (vs.map φ) x = (G vs x).map φ) (init : Array β) :
    L.foldl G' (init.map φ) = (L.foldl G init).map φ := by
  induction L generalizing init with
  | nil => rfl
  | cons x L ih =>
    simp only [List.foldl_cons]
    rw [h x (List.mem_cons_self ..), ih fun y hy => h y (List.mem_cons_of_mem _ hy)]

lemma foldr_map_comm {β γ : Type} (φ : β → β) (L : List γ) (G G' : γ → Array β → Array β)
    (h : ∀ x ∈ L, ∀ vs, G' x (vs.map φ) = (G x vs).map φ) (init : Array β) :
    L.foldr G' (init.map φ) = (L.foldr G init).map φ := by
  induction L with
  | nil => rfl
  | cons x L ih =>
    simp only [List.foldr_cons]
    rw [ih fun y hy => h y (List.mem_cons_of_mem _ hy), h x (List.mem_cons_self ..)]

lemma getD_map_permAlong (vs : Array (Tensor ℝ)) (m : Nat) :
    (vs.map (permAlong l σ)).getD m (fun _ => 0) = permAlong l σ (vs.getD m fun _ => 0) := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_map]
  cases vs[m]? <;> rfl

/-- The node kinds `natural` admits. -/
def boxNode : Node → Bool
  | .input .. | .leaf _ | .draw _ | .masked | .stop .. | .ein .. | .co .. | .red .. => true
  | _ => false

/-- `xs`, coordinates of the labels `ls`, with label `l`'s moved by `σ`. -/
def permList (l : Nat) (σ : Nat → Nat) (ls xs : List Nat) : List Nat :=
  (ls.zip xs).map fun (m, x) => if m = l then σ x else x

lemma permList_map (l : Nat) (σ : Nat → Nat) (ls : List Nat) (c : Coord) :
    permList l σ ls (ls.map c) = ls.map (c.permAt l σ) := by
  induction ls with
  | nil => rfl
  | cons m ls ih =>
    simp only [permList, List.map_cons, List.zip_cons_cons] at ih ⊢
    rw [ih]
    by_cases hm : m = l
    · subst hm
      simp [Coord.permAt]
    · simp [Coord.permAt, Coord.set_ne c _ hm, hm]

namespace Valued

variable (t : Valued)

/-- `env'` supplies `env`'s tensors with label `l`'s coordinates permuted by `σ`: the same extents, and each input,
    supplied leaf and draw node of `t` reads at `c` what `env` gives it at `c.permAt l σ`. -/
def Permuted (l : Nat) (σ : Nat → Nat) (env env' : Env ℝ) : Prop :=
  env'.ext = env.ext ∧
    (∀ n i ls, t.nd n = .input i ls → ∀ c : Coord, env'.input i (ls.map c) = env.input i (ls.map (c.permAt l σ))) ∧
    (∀ n ls, t.nd n = .leaf ls → ∀ c : Coord, env'.leaf n (ls.map c) = env.leaf n (ls.map (c.permAt l σ))) ∧
    (∀ n ls, t.nd n = .draw ls → ∀ c : Coord, env'.draw n (ls.map c) = env.draw n (ls.map (c.permAt l σ)))

/-- The labels of op input `i`'s node. -/
def inputLabels (i : Nat) : List Nat :=
  ((List.range t.term.nodes.size).findSome? fun n => match t.nd n with
    | .input j ls => if j = i then some ls else none
    | _ => none).getD []

/-- `env` with label `l`'s coordinates permuted by `σ` in each input, supplied leaf and draw. -/
def permute (l : Nat) (σ : Nat → Nat) (env : Env ℝ) : Env ℝ where
  ext := env.ext
  input i xs := env.input i (permList l σ (t.inputLabels i) xs)
  leaf n xs := env.leaf n (permList l σ (t.labelsOf n) xs)
  draw n xs := env.draw n (permList l σ (t.labelsOf n) xs)

lemma nd_lt {n i : Nat} {ls : List Nat} (h : t.nd n = .input i ls) : n < t.term.nodes.size := by
  by_contra hn
  simp [nd, node, Array.getD, hn] at h

lemma inputLabels_eq (ho : t.InputsOnce) {n i : Nat} {ls : List Nat} (h : t.nd n = .input i ls) :
    t.inputLabels i = ls := by
  unfold inputLabels
  cases hf : (List.range t.term.nodes.size).findSome? fun n => match t.nd n with
    | .input j ls => if j = i then some ls else none
    | _ => none with
  | none =>
    have := List.findSome?_eq_none_iff.1 hf n (List.mem_range.2 (t.nd_lt h))
    simp [h] at this
  | some ls' =>
    obtain ⟨m, hm, hfm⟩ := List.exists_of_findSome?_eq_some hf
    split at hfm
    · rename_i j ls'' hj
      split_ifs at hfm with hji
      subst hji
      cases ho m (List.mem_range.1 hm) n (t.nd_lt h) j ls'' ls hj h
      rw [h] at hj
      cases hj
      cases hfm
      rfl
    · cases hfm

/-- `permute` permutes: `Permuted` holds of it wherever each op input is read by one node (`evaluable`). -/
theorem permuted_permute (ho : t.InputsOnce) (l : Nat) (σ : Nat → Nat) (env : Env ℝ) :
    t.Permuted l σ env (t.permute l σ env) := by
  refine ⟨rfl, fun n i ls h c => ?_, fun n ls h c => ?_, fun n ls h c => ?_⟩
  · simp only [permute, t.inputLabels_eq ho h, permList_map]
  · simp only [permute, labelsOf, h, Node.labels, permList_map]
  · simp only [permute, labelsOf, h, Node.labels, permList_map]

lemma natural_node {l : Nat} (h : natural t l = true) {n : Nat} (hn : n < t.term.nodes.size) :
    boxNode (t.nd n) = true := by
  simp only [natural, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  have := h.2 n hn
  unfold boxNode
  split at this <;> simp_all

variable {t} {env env' : Env ℝ}

lemma step_permAlong (hσ : ∀ k, env.ext l ≤ k → σ k = k) (hP : t.Permuted l σ env env') {n : Nat}
    (hn : boxNode (t.nd n) = true) (f : Nat → Tensor ℝ) :
    t.step env' (fun m => permAlong l σ (f m)) n = permAlong l σ (t.step env f n) := by
  obtain ⟨hext, hin, hleaf, hdraw⟩ := hP
  unfold step
  unfold boxNode at hn
  split at hn <;> rename_i h <;> simp only [h, hext] <;> try contradiction
  all_goals first
    | rfl
    | exact funext (hin n _ _ h)
    | exact funext (hdraw n _ h)
    | exact funext (boxSum_permAt env.ext hσ _ (by intro; rfl))
    | split <;> first
      | rfl
      | exact funext (hleaf n _ h)
      | exact funext (boxSum_permAlong env.ext hσ _ _)
      | exact funext fun c => congrArg (· / _) (boxSum_permAlong env.ext hσ _ _ c)
      | exact funext (boxMax_permAlong env.ext hσ _ _)

lemma send_permAlong (hσ : ∀ k, env.ext l ≤ k → σ k = k) (hP : t.Permuted l σ env env') {n : Nat}
    (hn : boxNode (t.nd n) = true) (f : Nat → Tensor ℝ) (D : Tensor ℝ) :
    t.send env' (fun m => permAlong l σ (f m)) n (permAlong l σ D) =
      (t.send env f n D).map fun p => (p.1, permAlong l σ p.2) := by
  obtain ⟨hext, -, -, -⟩ := hP
  unfold send
  unfold boxNode at hn
  split at hn <;> rename_i h <;> simp only [h, hext] <;> try contradiction
  all_goals first
    | rfl
    | simp only [List.map_map]
      refine List.map_congr_left fun p _ => Prod.ext rfl (funext fun c => ?_)
      exact boxSum_permAt env.ext hσ _ (by intro; rfl) c
    | split <;> first
      | rfl
      | simp only [List.map_map]
        refine List.map_congr_left fun p _ => Prod.ext rfl (funext fun c => ?_)
        exact boxSum_permAt env.ext hσ _ (by intro; rfl) c
      | refine congrArg (fun g : Tensor ℝ => [((_ : Nat), g)]) (funext fun c => ?_)
        exact congrArg (fun s => D _ / s * _) (boxSum_permAt env.ext hσ _ (by intro; rfl) c)

variable (σ) in
/-- Over a term natural in `l`, permuting `l`'s coordinates in what the environment supplies permutes every node's
    value along `l` the same way. -/
theorem values_natural (hnat : natural t l = true) (hσ : ∀ k, env.ext l ≤ k → σ k = k)
    (hP : t.Permuted l σ env env') : t.values env' = (t.values env).map (permAlong l σ) := by
  unfold values valuesWith
  conv_lhs => rw [← Array.map_empty (f := permAlong l σ)]
  refine foldl_map_comm _ _ _ _ (fun n hn vs => ?_) _
  rw [Array.map_push]
  simp only [getD_map_permAlong]
  rw [step_permAlong hσ hP (t.natural_node hnat (List.mem_range.1 hn))]

variable (σ) in
theorem eval_natural (hnat : natural t l = true) (hσ : ∀ k, env.ext l ≤ k → σ k = k)
    (hP : t.Permuted l σ env env') : t.eval env' = permAlong l σ (t.eval env) := by
  unfold eval
  rw [values_natural σ hnat hσ hP, getD_map_permAlong]

variable (σ) in
/-- The reverse sweep commutes with the permutation too: a root cotangent permuted along `l` gives every node's
    cotangent permuted along `l`. -/
theorem cotangents_natural (hnat : natural t l = true) (hσ : ∀ k, env.ext l ≤ k → σ k = k)
    (hP : t.Permuted l σ env env') (dy : Tensor ℝ) :
    t.cotangents env' (permAlong l σ dy) = (t.cotangents env dy).map (permAlong l σ) := by
  have hv : t.valuesWith env' (fun _ => 0) (fun _ f => f) (fun _ f => f) =
      (t.valuesWith env (fun _ => 0) (fun _ f => f) (fun _ f => f)).map (permAlong l σ) :=
    values_natural σ hnat hσ hP
  unfold cotangents cotangentsWith
  simp only [hv, getD_map_permAlong]
  have hinit : (Array.replicate t.term.nodes.size (fun _ => (0 : ℝ))).set! t.term.root (permAlong l σ dy) =
      ((Array.replicate t.term.nodes.size fun _ => (0 : ℝ)).set! t.term.root dy).map (permAlong l σ) := by
    refine Array.ext (by simp) fun i h1 h2 => ?_
    simp only [Array.getElem_map, Array.set!_eq_setIfInBounds] at h1 h2 ⊢
    rw [Array.getElem_setIfInBounds (by simpa using h1), Array.getElem_setIfInBounds (by simpa using h2)]
    split_ifs <;> simp only [Array.getElem_replicate]
    rfl
  rw [hinit]
  refine foldr_map_comm _ _ _ _ (fun n hn cs => ?_) _
  rw [getD_map_permAlong, send_permAlong hσ hP (t.natural_node hnat (List.mem_range.1 hn)), List.foldl_map]
  refine foldl_map_comm _ _ _ _ (fun p _ vs => ?_) _
  ext1
  · simp
  · simp only [Array.getElem_modify, Array.getElem_map]
    split <;> rfl

end Valued

end TensorEngine.Core.Term
