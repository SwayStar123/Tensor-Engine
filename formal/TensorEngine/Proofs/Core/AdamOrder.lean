/- Trained support on the selected panel of the actual union. In particular
   no requirement that auxiliary registers retain their initial values. -/
import TensorEngine.Core.AdamOrder
import TensorEngine.Proofs.Core.AdamLink
import TensorEngine.Proofs.Core.AdamSupportExample
import TensorEngine.Proofs.AdamNet.BatchSupport

noncomputable section

namespace TensorEngine.Core.AdamCompile.Stream

open Programs Programs.AdamNet Plan Plan.Support

variable {b : Stream} {c : Cert.Cert} {h : compileOrderOpen c = .ok b}
  (ok : b.checkBounds) (D : b.Windows) (L : Libraries D)

local notation "P" => b.layout
local notation "B" => batches D L
local notation "T" => b.header.steps
local notation "clock" => AdamNet.Batch.clocks (Plan.schedule b.layout) b.header.steps
local notation "ix" => AdamNet.Batch.index T

include ok in
private theorem bounds :
    (P).run.ids.size < b.vocab ∧ b.vocab ≤ (P).cap ∧
    b.vocab-1 ≤ maxId (P) ∧ b.vocab-1 ≤ maxLabel (P) := by
  simpa only [checkBounds, Bool.and_eq_true, decide_eq_true_eq, and_assoc] using ok

private theorem token (d : b.Step) (x : b.Pos) :
    (b.sample D d x).1 < b.vocab ∧ (b.sample D d x).2 < b.vocab := by
  unfold sample
  exact ⟨Fin.isLt _,Fin.isLt _⟩

include ok in
private theorem fresh :
    ∃ v : (P).Col, v.val < b.vocab ∧ ∀ x : b.Pos, v.val ≠ (b.sample D 0 x).2 := by
  let f : b.Pos → Fin b.vocab := fun x => ⟨_,(token D 0 x).2⟩
  have hn : ¬ Function.Surjective f := by
    intro hs
    have hc := Fintype.card_le_of_surjective f hs
    rw [Fintype.card_fin,Fintype.card_fin] at hc
    exact (bounds ok).1.not_ge hc
  unfold Function.Surjective at hn
  push Not at hn
  obtain ⟨v,hv⟩ := hn
  exact ⟨⟨v.val,v.isLt.trans_le (bounds ok).2.1⟩,v.isLt,fun x e => hv x (Fin.ext e.symm)⟩

private abbrev frame (ok : b.checkBounds)
    (v : (P).Col) (hv : v.val < b.vocab) (hy : ∀ x, v.val ≠ (b.sample D 0 x).2)
    (s : ℕ) : Frame (P) where
  Tag := b.Step × (P).Tag
  Vec := (P).Tile ⊕ b.Step
  N := (B).union
  σ := clock
  wf := (B).union_wf
  poly := (B).union_poly
  tag := fun a => (ix s,a)
  key := Sum.inl
  inj := Sum.inl_injective
  init := fun _ => rfl
  ids := (b.panel D (ix s)).run.ids.read
  targets := (b.panel D (ix s)).run.targets.read
  bounds := fun x => (Nat.le_sub_one_of_lt (token D (ix s) x).1).trans (bounds ok).2.2.1
  δ := (L (ix s)).floors
  copy := AdamNet.Batch.copy (ix s)
  eval := AdamNet.Batch.copy_eval (ix s)
  rows := fun a e he => by
    change (b.panel D (ix s)).code a = .row e at he
    change AdamNet.Batch.line (ix s) (((b.panel D (ix s)).code a).ins (L (ix s))) = _
    rw [he]
    rfl
  fwd := fun a k e he => by
    change (b.panel D (ix s)).code a = .fwd k e at he
    change AdamNet.Batch.line (ix s) (((b.panel D (ix s)).code a).ins (L (ix s))) = _
    rw [he]
    rfl
  bwd := fun a k e he => by
    change (b.panel D (ix s)).code a = .bwd k e at he
    change AdamNet.Batch.line (ix s) (((b.panel D (ix s)).code a).ins (L (ix s))) = _
    rw [he]
    rfl
  active := fun t => t = s
  grad := by
    rintro t ht rfl k ξ
    exact (B).vgrad_limit (P).schedule k ht.le ξ
  pick := fun _ => v
  real := fun C _ _ => lt_of_le_of_lt (Nat.le_sub_one_of_lt hv) ((bounds ok).2.2.2.trans_lt C.labels)
  first := by
    rintro rfl _ _ x
    change v.val ≠ (b.panel D (ix 0)).run.targets.getD x.val 0
    rw [Column.getD, dite_eq_left (show x.val < (b.panel D (ix 0)).run.targets.size from x.isLt)]
    exact hy x

variable {i : b.layout.Key} {f : Fork b.layout i} (r : Residual f)
  (v : b.layout.Col) (hv : v.val < b.vocab) (hy : ∀ x, v.val ≠ (b.sample D 0 x).2)
  (x : b.layout.Pos) (a : b.layout.Col) (ha : a.val < b.layout.width i)

local notation "F" => frame D L ok v hv hy

private def trajectory : (B).union.GatedW clock T where
  panel := fun s => r.gated (F s) x a ha
  midKey := fun _ _ => rfl
  lastKey := by
    intro s t
    have e := (r.endPull (F s)).keys.trans (r.endPull (F t)).keys.symm
    exact congrArg (fun k => Sum.inl (Norm.gain (P) k)) (Prod.mk.inj e).1
  seed := by
    intro s t z
    have e := (r.endPull (F s)).keys.trans (r.endPull (F t)).keys.symm
    have hc := (Prod.mk.inj (Prod.mk.inj e).2).1
    have cols : ((r.endPull (F s)).C.head (F s) (r.endPull (F s)).N).col =
        ((r.endPull (F t)).C.head (F t) (r.endPull (F t)).N).col := by
      change (fun u : (P).Col => Sum.inl ((r.endPull (F s)).C.r,u,(P).zero) : (P).Col → (P).Tile ⊕ b.Step) =
        (fun u => Sum.inl ((r.endPull (F t)).C.r,u,(P).zero))
      rw [hc]
    funext j
    change ((r.endPull (F s)).C.head (F s) (r.endPull (F s)).N).seed v z j =
      ((r.endPull (F t)).C.head (F t) (r.endPull (F t)).N).seed v z j
    unfold Net.Sites.Head.seed
    have he : j = ((r.endPull (F s)).C.head (F s) (r.endPull (F s)).N).col v ↔
        j = ((r.endPull (F t)).C.head (F t) (r.endPull (F t)).N).col v := by rw [cols]
    have hm : j ∈ Set.range ((r.endPull (F s)).C.head (F s) (r.endPull (F s)).N).col ↔
        j ∈ Set.range ((r.endPull (F t)).C.head (F t) (r.endPull (F t)).N).col := by rw [cols]; rfl
    split_ifs <;> first | rfl | tauto
  mg := fun t ht => r.gradient (F t) a ha t ht rfl
  fg := fun t ht => (r.endPull (F t)).C.gradient (F t) (r.endPull (F t)).N t ht rfl
  first := fun y => mul_pos ((r.endPull (F 0)).sign rfl y) one_pos
  score := fun t _ => (r.endPull (F t)).C.score_ne (F t) t x (r.endPull (F t)).real

local notation "G" => trajectory ok D L r v hv hy x a ha

private lemma keeps (hk : b.layout.checkRetention) {t : ℕ} (ht : t ≤ T) : (G).Keeps t := by
  have hr := Plan.retained (L 0) hk ht
  have vec (k : (P).Tile) : (B).union.retainV clock t (.inl k) ≠ 0 := hr.2 k
  have free (k : (P).Tile ⊕ b.Step) (h : (B).union.vinit k = none) :
      (B).union.retainV clock t k ≠ 0 := by
    cases k with
    | inl k => exact vec k
    | inr k => contradiction
  let A := (G).panel t
  exact ⟨hr.1 _,hr.1 _,hr.1 _,free _ (A.mid.S A.i).free,
    vec (Norm.gain (P) f.m),vec (Norm.gain (P) (r.endPull (F t)).last),free _ (A.head.free A.v)⟩

/-- On every actual window stream, the selected pair at every product
    is realized by a *single* gated trajectory in the union, with both
    gain histories driven only by the panel selected at each step. -/
theorem checkSupport_sound (ok : b.checkSupport h) {i : b.layout.Key}
    (op : ((P).layer i).op = .mul) :
    ∃ g, (P).gate c i (b.origin h) = some g ∧
    ∃ f : Fork (P) i, ∀ (x : b.Pos) (a : (P).Col) (ha : a.val < (P).width i),
    ∃ A : (B).union.GatedW clock T, ∀ t ≤ T, A.Keeps t ∧ ∀ slot : Bool,
      let pr := g.pair x a ha slot
      let J := A.panel t
      pr = ((i,x,a,.cot), ((if slot = f.b then f.act else f.v),x,a,.value)) ∧ ∀ ξ,
        (J.dy.row J.i).outW clock T t ξ =
          coef (P) f.v * (B).limitW (P).schedule t (.row pr.1) ξ ∧
        (B).limitW (P).schedule t (.row pr.2) ξ =
          if slot = f.b then Ops.silu ((J.act.row J.i).outW clock T t ξ)
          else J.lin.outW clock T t ξ := by
  obtain ⟨hb,hsup⟩ := Bool.and_eq_true_iff.mp ok
  have hk := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp hsup).1).1
  have hg := Plan.exact_at hsup op
  have he : ((P).gate c i (b.origin h)).isSome := by
    simpa [op] using List.all_eq_true.mp (Bool.and_eq_true_iff.mp hsup).2 i (by simp)
  obtain ⟨g,eg⟩ := Option.isSome_iff_exists.mp he
  obtain ⟨v,hv,hy⟩ := fresh hb D
  unfold supportsGated gatedAt at hg
  have hc := (Bool.and_eq_true_iff.mp hg).2
  split at hc
  · next f r _ =>
    refine ⟨g,eg,f,fun x a ha => ⟨trajectory hb D L r v hv hy x a ha,?_⟩⟩
    intro t ht
    refine ⟨keeps hb D L r v hv hy x a ha hk ht, fun slot =>
      ⟨pair_tag g f x a ha slot,?_⟩⟩
    intro ξ
    rw [pair_tag g f x a ha slot]
    let J := frame D L hb v hv hy t
    refine ⟨f.dy_eq J x a ξ,?_⟩
    split
    · exact (act_eq J ξ f.silu f.arg x a).trans (congrArg Ops.silu (f.active_eq J x a ξ).symm)
    · exact (f.linear_eq J x a ξ).symm
  · contradiction

/-- Joint nonzero support for the actual current cotangent and other
    operand in the changing-data Gaussian limit. -/
theorem checked_joint (ok : b.checkSupport h) {i : b.layout.Key}
    (op : ((P).layer i).op = .mul) :
    ∃ g, (P).gate c i (b.origin h) = some g ∧
      ∀ (x : b.Pos) (a : (P).Col) (ha : a.val < (P).width i) (t : ℕ), t ≤ T →
        ∀ slot : Bool, let pr := g.pair x a ha slot
        ∃ ξ, (B).limitW (P).schedule t (.row pr.1) ξ ≠ 0 ∧
             (B).limitW (P).schedule t (.row pr.2) ξ ≠ 0 := by
  obtain ⟨g,hg,f,hf⟩ := checkSupport_sound D L ok op
  refine ⟨g,hg,?_⟩
  intro x a ha t ht slot
  obtain ⟨A,hA⟩ := hf x a ha
  obtain ⟨hk,he⟩ := hA t ht
  let J := A.panel t
  let e := if slot = f.b then RE.lip Ops.silu (J.act.row J.i).expr else J.lin.expr
  obtain ⟨ξ,hd,hv⟩ := A.support (B).union_poly (B).union_wf ht hk e (by unfold e; split <;> simp [J])
  have heq := (he slot).2 ξ
  refine ⟨ξ, right_ne_zero_of_mul (ne_of_eq_of_ne heq.1.symm hd), ne_of_eq_of_ne heq.2 ?_⟩
  unfold e at hv
  split <;> rename_i hb <;> simp only [hb, ↓reduceIte] at hv <;> exact hv

#print axioms checkSupport_sound
#print axioms checked_joint

end TensorEngine.Core.AdamCompile.Stream

namespace TensorEngine.Core.AdamCompile.Stream.Witness

open Programs Programs.AdamNet Plan Plan.Support
open private Example.layers Example.md from TensorEngine.Proofs.Core.AdamSupportExample

/-- Two classes, one actual token per batch. At step one the previously
    missing class is the target. Both embedding and target change. -/
private def demo : Stream.Closed :=
  let b : Stream := ⟨⟨9/10,19/20,3,1,![1/2,1,1/4]⟩, ⟨"",1,1,by decide⟩, 2, by decide,
    Example.layers Example.md, by
      norm_num [Header.valid, Header.fill, ready, Example.layers]
      intro i
      fin_cases i <;> norm_num [Group.eps]⟩
  ⟨b,by rfl⟩

private def windows : demo.family.Windows :=
  fun t _ j => if t.val % 2 = j.val then (0 : Fin 2) else (1 : Fin 2)

local notation "Q" => Stream.layout (Stream.Closed.family demo)
local notation "Z" => (Stream.Closed.libraries demo windows fun _ => Subtype.mk 1 one_pos)
local notation "U" => Stream.batches windows Z
local notation "σ₀" => AdamNet.Batch.clocks (Plan.schedule Q) 3

private def gate : (Q).Key := ⟨5, by decide⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
private theorem accepted : demo.family.checkBounds ∧ (Q).checkRetention ∧ (Q).supportsGated gate := by
  refine ⟨by decide +kernel, ?_, by decide +kernel⟩
  apply checkRetention_iff.mpr
  have h : ∀ (i : Fin 10) (t : Fin 3),
      let g := ((Q).layer i).group
      1 - g.lr0 * (Q).run.rate t * g.wd0 ≠ 0 := by decide +kernel
  exact fun i t ht => h i ⟨t,ht⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
private theorem moving :
    ∃ A : (U).union.GatedW σ₀ 3,
      (∀ t ≤ 3, A.Keeps t) ∧ (U).union.vlr (A.panel 0).mid.gain ≠ 0 ∧
        ((σ₀).vec (A.panel 0).mid.gain).rate 0 ≠ 0 := by
  obtain ⟨ok,hk,hg⟩ := accepted
  obtain ⟨v,hv,hy⟩ := fresh ok windows
  have ha : (Q).zero.val < (Q).width gate := by decide +kernel
  unfold supportsGated gatedAt at hg
  have hc := (Bool.and_eq_true_iff.mp hg).2
  split at hc
  · next f r _ =>
    let A := trajectory ok windows Z r v hv hy (0 : Fin 1) (Q).zero ha
    refine ⟨A, fun t ht => keeps ok windows Z r v hv hy (0 : Fin 1) (Q).zero ha hk ht, ?_, ?_⟩
    · have rate : ∀ i : Fin 10, ((Q).layer i).group.lr ≠ 0 := by decide +kernel
      change (((Q).layer f.m).group.lr : ℝ) ≠ 0
      exact_mod_cast rate f.m
    · change ((Q).run.rate 0 : ℝ) ≠ 0
      exact_mod_cast (show (Q).run.rate 0 ≠ 0 by decide +kernel)
  · contradiction

/- A scheduled network on alternating examples: the gain changes
    beyond decay, and both trained products have positive limit. -/
set_option maxRecDepth 8192 in
theorem changing :
    let N := (U).union
    ∃ A : N.GatedW σ₀ 3,
      (let k := (A.panel 0).mid.gain
       let base := N.retainV σ₀ 1 k * (A.panel 0).mid.base
       ∃ c > (0 : ℝ), RowStats (M := N.nMat 3) (fun _ z j =>
         (N.trainedW σ₀ 3 z 1 (.vpar k) j - base)^2) c) ∧
      ∀ t ≤ 3, let J := A.panel t
        ∀ e ∈ [J.lin.expr, RE.lip Ops.silu (J.act.row J.i).expr],
          ∃ c > (0 : ℝ), RowStats (M := N.nMat 3) (fun _ z j =>
            Ops.mulElem (N.trainedW σ₀ 3 z t (J.dy.row J.i).expr j)
              (N.trainedW σ₀ 3 z t e j) ^ 2) c := by
  obtain ⟨A,hk,h₁,h₂⟩ := moving
  refine ⟨A, A.movement (U).union_poly (U).union_wf (by decide) h₁ h₂, ?_⟩
  intro t ht J e he
  exact ⟨_,A.trained (U).union_poly (U).union_wf ht (hk t ht) e he⟩

#print axioms changing

end TensorEngine.Core.AdamCompile.Stream.Witness

namespace TensorEngine.Core.AdamCompile.Stream.Seal

variable {axis : String} (z : Seal axis) (D : z.family.Windows)

def libraries (δ : z.family.Floors) : Libraries D where
  floors := δ
  get := fun d => (z.atStep D d).library δ
  shared := fun _ => rfl

/-- Linking every concrete panel directly would give the same result.
    The compiler performs neither T link passes nor a scan of the data. -/
theorem linked_at (d : z.family.Step) :
    (link axis (z.family.panel D d)).bind bindFactors = .ok (z.atStep D d) := by
  let p := z.family.panel D d
  have hm : missingWith p (Link.resolved axis) = none := z.linked
  have hb : 0 < p.run.seq ∧ p.run.ids.size % p.run.seq = 0 := z.batch
  have found : ((List.finRange p.layers.size).find? fun i =>
      (Link.multiplier (p.layer i)).isNone) = none := by
    refine List.find?_eq_none.mpr fun i _ => ?_
    have hi : (Link.multiplier (p.layer i)).isSome := z.supplied i
    simpa [Option.isSome_iff_ne_none] using hi
  change (link axis p).bind bindFactors = _
  unfold link
  rw [dite_eq_left hb]
  split
  · simp only [Except.bind, pure, Except.pure, bindFactors]
    split
    · rfl
    · rename_i h; cases found.symm.trans h
  · rename_i h; cases hm.symm.trans h

#print axioms linked_at
end TensorEngine.Core.AdamCompile.Stream.Seal

namespace TensorEngine.Core.AdamCompile.Stream.Seal

open Programs Programs.AdamNet

/-- On the changing trajectory the union decoder of each real head
    coordinate agrees with the checked valuation, including reverse slots.
    This is a separate fidelity statement, not used by the mul order proof. -/
theorem decoded {axis : String} (z : Seal axis) (D : z.family.Windows) (δ : z.family.Floors)
    {t n : ℕ} (ht : t ≤ z.family.header.steps)
    (i : z.family.layout.Key) {s : String} (hi : (z.family.layout.layer i).op = .head s) :
    let T := z.family.header.steps
    let d := Batch.index T t
    let p := z.family.layout
    let u := z.atStep D d
    let L := z.libraries D δ
    let B := batches D L
    let N := B.union
    let σ := Batch.clocks p.schedule T
    ∃ vt, Netsor.termOf (p.layer i).g = some vt ∧
      ∀ (Z : B.Draw n) (x : z.family.Pos) (j : Fin n)
        (e : Option Bool) (a : Fin (u.size i e)),
        let A := train D L (N.W0 T Z) (fun k => N.g0 T Z (.inl k)) t
        let k := (u.matched i hi).kernel
        let tag := u.tag i x (Fin.castLE (u.size_le i e) a) e
        N.decodeW σ T t (.row (d,tag))
          (Programs.Outer.row Programs.Outer.ordM (N.kernelW σ)
            (N.gvarsW σ T Z) (2 * N.K T) le_rfl j) =
          Link.run (u.point x j) (u.tensor k (u.panels i δ (fun m => u.scalar m) A e)) k
            (p.floor δ i) (u.scalar i) vt e a := by
  intro T d p u L B N σ
  refine ⟨_,(u.matched i hi).source,?_⟩
  intro Z x j e a A k tag
  exact (Stream.decoded D L ht Z tag j).symm.trans
    (u.toLinked.pass_eq i hi δ _ (u.matched i hi).source A x _ j e a.isLt)

#print axioms decoded

end TensorEngine.Core.AdamCompile.Stream.Seal
