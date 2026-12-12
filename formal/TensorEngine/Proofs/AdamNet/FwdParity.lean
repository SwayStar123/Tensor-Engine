/- Sign classes (`AdamNet.Parity`) of the generated network: the adjoints of an expression whose maps are tame
   (the arguments of its maps have even class, its vector gains are even) have the class of the cotangent they push
   (`FE.vjpRow_par`, `vjpVec_par`, `vjpMom_par`); so the adjoint rows, pair moments, gradient factors and transposed
   uses of `FNet.net` inherit their classes from the cotangents of the forward instructions, with no per-tag unfolding
   of the backward. -/
import TensorEngine.Proofs.AdamNet.FwdTags
import TensorEngine.Proofs.AdamNet.Parity

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

variable {Tag Mat Vec G : Type}

lemma RE.hasPar_map {ρ : G → SignType} {ρv : Vec → SignType} (g : Tag → G) :
    ∀ (e : RE Tag Vec) (s : SignType), (e.map g).HasPar ρ ρv s ↔ e.HasPar (ρ ∘ g) ρv s
  | .row _, _ | .vpar _, _ | .cst _, _ => Iff.rfl
  | .sum es, s => forall_congr' fun i => hasPar_map g (es i) s
  | .scl _ _ e, s => or_congr (hasPar_map g e s) Iff.rfl
  | .lip _ e, _ => exists_congr fun q => and_congr (hasPar_map g e q) Iff.rfl
  | .bmul _ e e', _ => exists_congr fun q => exists_congr fun q' => exists_congr fun _ =>
      and_congr (hasPar_map g e q) (and_congr (hasPar_map g e' q') Iff.rfl)
  | .vmul _ e, _ => exists_congr fun q => and_congr (hasPar_map g e q) Iff.rfl

lemma RE.HasPar.scl {ρ : G → SignType} {ρv : Vec → SignType} {k : ℕ} {σ : (Fin k → ℝ) → ℝ} {ms : Fin k → G}
    {e : RE G Vec} {s : SignType} (h : e.HasPar ρ ρv s) : (RE.scl σ ms e).HasPar ρ ρv s := Or.inl h

namespace FE

variable [DecidableEq Tag] [DecidableEq Vec] {ρ : G → SignType} {ρv : Vec → SignType} {f : Tag → G}

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- The row expression through f has class s iff the one through the identity does under ρ ∘ f. -/
lemma toRE_hasPar : ∀ (e : FE Tag Vec) (s : SignType), (e.toRE f).HasPar ρ ρv s ↔ (e.toRE id).HasPar (ρ ∘ f) ρv s
  | .row _, _ | .vpar _, _ | .cst _, _ => Iff.rfl
  | .sum es, s => forall_congr' fun i => toRE_hasPar (es i) s
  | .scl _ _ _ e, s => or_congr (toRE_hasPar e s) Iff.rfl
  | .lip _ _ e, _ => exists_congr fun q => and_congr (toRE_hasPar e q) Iff.rfl
  | .vmul _ e, _ => exists_congr fun q => and_congr (toRE_hasPar e q) Iff.rfl

variable (ρf : Tag → SignType) (ρv : Vec → SignType)

/-- Every map's argument has even class and every gain is even: the cotangents keep their class through e. -/
def Tame : FE Tag Vec → Prop
  | row _ | vpar _ | cst _ => True
  | sum es => ∀ i, (es i).Tame
  | scl _ _ _ e | lip _ _ e => (e.toRE id).HasPar ρf ρv 1 ∧ e.Tame
  | vmul v e => ρv v = 1 ∧ (e.toRE id).HasPar ρf ρv 1 ∧ e.Tame

/-- No row leaf of e is the row a. -/
def Avoids (a : Tag) : FE Tag Vec → Prop
  | row b => b ≠ a
  | vpar _ | cst _ => True
  | sum es => ∀ i, (es i).Avoids a
  | scl _ _ _ e | lip _ _ e | vmul _ e => e.Avoids a

variable {ρv}

omit [DecidableEq Tag] [DecidableEq Vec] in
lemma hasPar_bmul {g' : ℝ → ℝ} {e : FE Tag Vec} {ē : RE G Vec} {s : SignType}
    (he : (e.toRE id).HasPar (ρ ∘ f) ρv 1) (h : ē.HasPar ρ ρv s) : (RE.bmul g' (e.toRE f) ē).HasPar ρ ρv s :=
  ⟨1, s, 1, (toRE_hasPar e 1).2 he, h, GPar.one _, Or.inr (one_mul s)⟩

omit [DecidableEq Vec] in
lemma hasPar_vmul {v : Vec} {ē : RE G Vec} {s : SignType} (hv : ρv v = 1) (h : ē.HasPar ρ ρv s) :
    (RE.vmul v ē).HasPar ρ ρv s :=
  ⟨s, h, Or.inr (hv ▸ one_mul s)⟩

omit [DecidableEq Vec] in
/-- The push of a cotangent of class s through a tame expression to the row a has class s (or is zero). -/
lemma vjpRow_par (a : Tag) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec) {s : SignType}, e.Tame (ρ ∘ f) ρv → (e.Avoids a ∨ ē.HasPar ρ ρv s) →
      (e.vjpRow f a ē).HasPar ρ ρv s
  | .row b, ē, s, _, h => by
    unfold vjpRow
    split_ifs with hb
    · exact h.resolve_left fun h => h hb
    · exact Or.inl rfl
  | .vpar _, _, _, _, _ | .cst _, _, _, _, _ => Or.inl rfl
  | .sum es, ē, s, hT, h => fun i => vjpRow_par a (es i) ē (hT i) (h.imp (· i) id)
  | .scl σ _ ms e, ē, s, hT, h => vjpRow_par a e _ hT.2 (h.imp id RE.HasPar.scl)
  | .lip _ g' e, ē, s, hT, h => vjpRow_par a e _ hT.2 (h.imp id (hasPar_bmul hT.1))
  | .vmul v e, ē, s, hT, h => vjpRow_par a e _ hT.2.2 (h.imp id (hasPar_vmul hT.1))

omit [DecidableEq Tag] in
/-- The pairs pushed to the vector parameter v have class s on the left and are even on the right. -/
lemma vjpVec_par (v : Vec) :
    ∀ (e : FE Tag Vec) (ē : RE G Vec) {s : SignType}, e.Tame (ρ ∘ f) ρv → ē.HasPar ρ ρv s →
      ∀ q ∈ e.vjpVec f v ē, q.1.HasPar ρ ρv s ∧ q.2.HasPar ρ ρv 1
  | .row _, _, _, _, _, q, hq => by simp [vjpVec] at hq
  | .vpar v', ē, s, _, h, q, hq => by
    unfold vjpVec at hq
    split_ifs at hq
    · obtain rfl := List.mem_singleton.1 hq
      exact ⟨h, Or.inr rfl⟩
    · simp at hq
  | .cst _, _, _, _, _, q, hq => by simp [vjpVec] at hq
  | .sum es, ē, s, hT, h, q, hq => by
    obtain ⟨l, hl, hq⟩ := List.mem_flatten.1 hq
    obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hl
    exact vjpVec_par v (es i) ē (hT i) h q hq
  | .scl σ _ ms e, ē, s, hT, h, q, hq => vjpVec_par v e _ hT.2 (RE.HasPar.scl h) q hq
  | .lip _ g' e, ē, s, hT, h, q, hq => vjpVec_par v e _ hT.2 (hasPar_bmul hT.1 h) q hq
  | .vmul v' e, ē, s, hT, h, q, hq => by
    rcases List.mem_append.1 hq with hq | hq
    · split_ifs at hq
      · obtain rfl := List.mem_singleton.1 hq
        exact ⟨h, (toRE_hasPar e 1).2 hT.2.1⟩
      · simp at hq
    · exact vjpVec_par v e _ hT.2.2 (hasPar_vmul hT.1 h) q hq

omit [DecidableEq Tag] [DecidableEq Vec] in
/-- The moment terms pushed from a cotangent of class s have an even left factor and a right factor of class s. -/
lemma vjpMom_par :
    ∀ (e : FE Tag Vec) (ē : RE G Vec) {s : SignType}, e.Tame (ρ ∘ f) ρv → ē.HasPar ρ ρv s →
      ∀ t ∈ e.vjpMom f ē, t.l.HasPar ρ ρv 1 ∧ t.r.HasPar ρ ρv s
  | .row _, _, _, _, _, t, ht | .vpar _, _, _, _, _, t, ht | .cst _, _, _, _, _, t, ht => by simp [vjpMom] at ht
  | .sum es, ē, s, hT, h, t, ht => by
    obtain ⟨l, hl, ht⟩ := List.mem_flatten.1 ht
    obtain ⟨i, rfl⟩ := List.mem_ofFn.1 hl
    exact vjpMom_par (es i) ē (hT i) h t ht
  | .scl σ dσ ms e, ē, s, hT, h, t, ht => by
    rcases List.mem_append.1 ht with ht | ht
    · obtain ⟨j, rfl⟩ := List.mem_ofFn.1 ht
      exact ⟨(toRE_hasPar e 1).2 hT.1, h⟩
    · exact vjpMom_par e _ hT.2 (RE.HasPar.scl h) t ht
  | .lip _ g' e, ē, s, hT, h, t, ht => vjpMom_par e _ hT.2 (hasPar_bmul hT.1 h) t ht
  | .vmul v e, ē, s, hT, h, t, ht => vjpMom_par e _ hT.2.2 (hasPar_vmul hT.1 h) t ht

end FE

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] {F : FNet Tag Mat Vec}

section Classes

variable {ρ : F.GTag → SignType} {ρv : Vec → SignType}

/-- Every forward expression's pushed cotangent is tame. -/
def Tame (ρ : F.GTag → SignType) (ρv : Vec → SignType) : Prop :=
  ∀ c, ∀ p ∈ F.cots c, p.1.Tame (ρ ∘ F.fw) ρv

omit [DecidableEq Mat] in
omit [DecidableEq Vec] in
/-- **The adjoint row of a tame network has class κ a**, if every cotangent pushed to a has it. -/
lemma adRow_par (hT : F.Tame ρ ρv) (κ : Tag → SignType)
    (h : ∀ c, ∀ p ∈ F.cots c, ∀ a, ¬ p.1.Avoids a → p.2.HasPar (ρ ∘ Sum.inl) ρv (κ a)) (a : Tag) :
    (F.adRow a).HasPar ρ ρv (κ a) := fun c i => by
  have hp := List.get_mem (F.cots ((Fintype.equivFin Tag).symm c)) i
  exact FE.vjpRow_par a _ _ (hT _ _ hp) ((em _).imp_right fun ha => (RE.hasPar_map _ _ _).2 (h _ _ hp a ha))

omit [DecidableEq Mat] in
omit [DecidableEq Tag] [DecidableEq Vec] in
/-- The pair moment j of c has class s' if the cotangents of c with moment maps have a class s refining to it. -/
lemma pm_par (hT : F.Tame ρ ρv) {c : Tag} {s s' : SignType}
    (h : ∀ p ∈ F.cots c, p.1.NoScl ∨ p.2.HasPar (ρ ∘ Sum.inl) ρv s) (hs : Refines s s') (j : Fin (F.nmt c)) :
    ∃ q q', (F.term c j).l.HasPar ρ ρv q ∧ (F.term c j).r.HasPar ρ ρv q' ∧ Refines (q * q') s' := by
  obtain ⟨p, hp, ht⟩ := mem_momTerms (List.get_mem (F.momTerms c) j)
  have h' := FE.vjpMom_par (ρ := ρ ∘ Sum.inl) (f := BTag.fw) p.1 p.2 (hT c p hp)
    ((h p hp).resolve_left fun hn => by simp [FE.vjpMom_of_not _ _ hn] at ht)
  refine ⟨1, s, (RE.hasPar_map _ _ _).2 (h' _ ht).1, (RE.hasPar_map _ _ _).2 (h' _ ht).2, ?_⟩
  rcases hs with rfl | rfl <;> simp [Refines]


end Classes

section Steps

variable [Fintype Vec] [Fintype Mat] {ρ : ℕ → F.GTag → SignType} {ρv : ℕ → Vec → SignType}

omit [Fintype Vec] [Fintype Mat] in
@[simp] lemma net_ins : F.net.ins = F.gins := rfl

omit [Fintype Vec] [Fintype Mat] in
/-- The own factors of matrix k's uses have class s at every step before t if the adjoints of those uses do. -/
lemma ownPar_l {k : Mat} {t : ℕ} {s : SignType} (h : ∀ r < t, ∀ a e, F.ins a = .fwd k e → Refines (ρ r (.inl (.ad a)))
  s)
 : F.net.OwnPar ρ ρv k false t s := fun r hr p => by
  show ((F.gmgrad k).l p).HasPar (ρ r) (ρv r) s
  simp only [gmgrad]
  split
  · next k' e he =>
    split_ifs with hk
    · exact h r hr _ e (hk ▸ he)
    · exact Or.inl rfl
  · exact Or.inl rfl

/-- The adjoint of a row or a use has its class, given the tame cotangents' classes. -/
lemma insPar_ad_row {T : ℕ} {fm : Mat → Bool}
    {t : ℕ} (hT : F.Tame (ρ t) (ρv t))
    (h : ∀ c, ∀ p ∈ F.cots c, ∀ a, ¬ p.1.Avoids a → p.2.HasPar (ρ t ∘ Sum.inl) (ρv t) (ρ t (.inl (.ad a)))) {a : Tag}
    (hm : ∀ e e', F.ins a ≠ .mom e e') : F.net.InsPar T fm ρ ρv t (.inl (.ad a)) := by
  have := adRow_par hT (fun a => ρ t (.inl (.ad a))) h a
  rcases h' : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
  · simpa only [Net.InsPar, net, gins, h'] using this
  · simpa only [Net.InsPar, net, gins, h'] using this
  · exact absurd h' (hm e e')

/-- The adjoint of a moment has the class of its expression. -/
lemma insPar_ad_mom {T : ℕ} {fm : Mat → Bool} {t : ℕ} {a : Tag} {e e' : FE Tag Vec} (h : F.ins a = .mom e e')
    (hq : (F.adMom a).HasPar (ρ t) (ρv t) (ρ t (.inl (.ad a)))) : F.net.InsPar T fm ρ ρv t (.inl (.ad a)) := by
  rw [Net.InsPar, ins_ad_mom h]
  exact Or.inl ⟨1, _, Or.inr rfl, hq, Or.inr (one_mul _)⟩

omit [DecidableEq Vec] [DecidableEq Mat] [Fintype Vec] [Fintype Mat] in
/-- The adjoint of a moment is even when its class is, whatever the terms. -/
lemma adMom_par_one {ρ : F.GTag → SignType} {ρv : Vec → SignType} (b : Tag) : (F.adMom b).HasPar ρ ρv 1 := by
  intro i
  fin_cases i
  · exact RE.HasPar.scl (Or.inr rfl)
  · intro c j
    dsimp only
    split_ifs
    · exact RE.HasPar.scl (Or.inr rfl)
    · exact Or.inl rfl

omit [DecidableEq Vec] [DecidableEq Mat] [Fintype Vec] [Fintype Mat] in
/-- The adjoint of a moment that is no loss argument has every class if the pair moments of its terms are not even. -/
lemma adMom_par {ρ : F.GTag → SignType} {ρv : Vec → SignType} {b : Tag} (s : SignType) (hl : ∀ i, F.loss i ≠ b)
    (hp : ∀ c j, (F.term c j).b = b → ρ (.inr ⟨c, j⟩) ≠ 1) : (F.adMom b).HasPar ρ ρv s := by
  intro i
  fin_cases i
  · refine Or.inr fun u _ => Finset.sum_eq_zero fun i _ => ?_
    simp [hl i]
  · intro c j
    dsimp only
    split_ifs with hb
    · refine Or.inr fun u hu => ?_
      simp [hu (Fin.last _) (by simpa [Fin.snoc] using hp _ _ hb)]
    · exact Or.inl rfl

/-- The pair moments have their class from their cotangents' class. -/
lemma insPar_pm {T : ℕ} {fm : Mat → Bool}
    {t : ℕ} (hT : F.Tame (ρ t) (ρv t)) {c : Tag} {s : SignType}
    (h : ∀ p ∈ F.cots c, p.1.NoScl ∨ p.2.HasPar (ρ t ∘ Sum.inl) (ρv t) s) (j : Fin (F.nmt c))
    (hs : Refines s (ρ t (.inr ⟨c, j⟩))) : F.net.InsPar T fm ρ ρv t (.inr ⟨c, j⟩) :=
  Or.inl (pm_par hT h hs j)

/-- The transposed use at step 0 has class s if the adjoint's class times the flip sign refines to it. -/
lemma insPar_tu {T : ℕ} {fm : Mat → Bool}
    {a : Tag} (h : ∀ k e, F.ins a = .fwd k e → Refines (flipSign (fm k) * ρ 0 (.inl (.ad a))) (ρ 0 (.inl (.tu a)))) :
    F.net.InsPar T fm ρ ρv 0 (.inl (.tu a)) := by
  rcases h' : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [Net.InsPar, ins_tu_fwd h']
    exact ⟨_, Or.inr rfl, h k e h', Or.inl fun r hr => absurd hr (Nat.not_lt_zero r)⟩
  all_goals simp [Net.InsPar, net, gins, h', RE.HasPar]

omit [Fintype Vec] [Fintype Mat] in
/-- The gradient factors of vector parameter v at steps before t have the class of v at t, given tame cotangents. -/
lemma vecPar_grad {t : ℕ} (v : Vec)
    (hT : ∀ r < t, F.Tame (ρ r) (ρv r))
    (h : ∀ r < t, ∀ c, ∀ p ∈ F.cots c, p.1.NoVpar v ∨ p.2.HasPar (ρ r ∘ Sum.inl) (ρv r) (ρv t v)) :
    ∀ r < t, ∀ p, ∃ q q', ((F.net.vgrad v).l p).HasPar (ρ r) (ρv r) q ∧ ((F.net.vgrad v).r p).HasPar (ρ r) (ρv r) q' ∧
      Refines (q * q') (ρv t v) := fun r hr i => by
  have hi : (F.vpairs v).get i ∈ F.vpairs v := List.get_mem _ i
  obtain ⟨l, hl, hi⟩ := List.mem_flatten.1 hi
  obtain ⟨c, -, rfl⟩ := List.mem_map.1 hl
  obtain ⟨l', hl', hi⟩ := List.mem_flatten.1 hi
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hl'
  have hr' := (h r hr _ p hp).resolve_left fun hn => by simp [FE.vjpVec_of_not _ _ hn] at hi
  have := FE.vjpVec_par (ρ := ρ r) (f := F.fw) v p.1 _ (hT r hr _ p hp) ((RE.hasPar_map _ _ _).2 hr') _ hi
  exact ⟨ρv t v, 1, this.1, this.2, Or.inr (mul_one _)⟩

/-- The slots of step 0 are the first ones, and below them there is no later step. -/
lemma _root_.TensorEngine.Programs.AdamNet.Net.step_zero {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec]
    {net : Net Tag Mat Vec} {a : Tag} {t : ℕ} (h : net.slot a t < Fintype.card Vec + Fintype.card Tag) : t = 0 := by
  by_contra ht
  have := Nat.le_mul_of_pos_left (Fintype.card Tag) (Nat.pos_of_ne_zero ht)
  unfold Net.slot at h
  omega

lemma _root_.TensorEngine.Programs.AdamNet.Net.slot_zero_lt {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec]
    (net : Net Tag Mat Vec) (a : Tag) : net.slot a 0 < Fintype.card Vec + Fintype.card Tag := by
  have := net.N.lt_card a
  unfold Net.slot
  omega

/-- No factor is an own factor before step 0. -/
@[simp] lemma _root_.TensorEngine.Programs.AdamNet.Net.ownPar_zero {Tag Mat Vec : Type} [Fintype Tag]
    (net : Net Tag Mat Vec) (ρ : ℕ → Tag → SignType) (ρv : ℕ → Vec → SignType) (k : Mat) (tr : Bool) (s : SignType) :
    net.OwnPar ρ ρv k tr 0 s := fun r hr => absurd hr (Nat.not_lt_zero r)

end Steps

end FNet

end TensorEngine.Programs.AdamNet
