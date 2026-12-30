/- The exported forward marks are independent of every stream port. Give
   the ports arbitrary values, even depending on the entire draw. Each
   marked occurrence of the decoded terms still agrees pointwise with
   one representative tape on a measure-preserving projection. The loop
   sizes and schedule are trusted certificate data. -/
import TensorEngine.Proofs.Core.NetsorTermPasses

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor.Stream

open TensorEngine.Rules Cert TensorEngine.Programs TensorEngine.Solver TensorEngine.Rate
open _root_.TensorEngine.Core.Term (Valued Env)

variable {c : Cert} {p : Prog} {d : Depth} {n : ℕ} {μ : Model} {s : Slice} {g : GOp}

theorem topological (hc : compile c = .ok p) {i : ℕ} (hi : c.ops[i]? = some g)
    {u : String} (hu : u ∈ g.ins) (hp : produced c u = true) :
    ∃ j < i, ∃ a, c.ops[j]? = some a ∧ a.out = u := by
  obtain ⟨a, ha, he⟩ := List.any_eq_true.mp hp
  obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp ha
  have he := beq_iff_eq.mp he
  exact ⟨j, compile_earlier hc hj hi (he.symm ▸ hu), a, hj, he⟩

def last (c : Cert) (d : Depth) := ((unroll c d).map Prod.snd).foldr max 0

/-- Each slot has a bank of independent copies. A tied slot reads copy zero. -/
abbrev Draw (c : Cert) (p : Prog) (d : Depth) (μ : Model) (n : ℕ) :=
  Idx (p.matrices μ) n → Fin (last c d + 1) → ℝ

def law (c : Cert) (p : Prog) (d : Depth) (μ : Model) (n : ℕ) : Measure (Draw c p d μ n) :=
  Measure.pi fun _ => Measure.pi fun _ => gaussianReal 0 1

def address (c : Cert) (p : Prog) (d : Depth) (k m : ℕ) : Fin (last c d + 1) :=
  ⟨min (slot c p k m) (last c d), Nat.lt_succ_of_le (min_le_right ..)⟩

theorem address_eq {k : ℕ} (h : (g, k) ∈ unroll c d) (m : ℕ) :
    (address c p d k m).val = slot c p k m := by
  have aux (l : List ℕ) (hk : k ∈ l) : k ≤ l.foldr max 0 := by
    induction l with
    | nil => simp at hk
    | cons a l ih =>
      rcases List.mem_cons.mp hk with rfl | hm
      · exact le_max_left ..
      · exact (ih hm).trans (le_max_right ..)
  apply min_eq_left
  have hk : k ≤ last c d := aux _ (List.mem_map.mpr ⟨_, h, rfl⟩)
  unfold slot
  split <;> omega

def view (W : Draw c p d μ n) (k : ℕ) : Idx (p.matrices μ) n → ℝ :=
  fun i => W i (address c p d k i.1)

theorem view_preserving (c : Cert) (p : Prog) (d : Depth) (μ : Model) (n k : ℕ) :
    MeasurePreserving (fun W : Draw c p d μ n => view W k) (law c p d μ n) (matsLaw (p.matrices μ) n) :=
  measurePreserving_pi (fun _ => Measure.pi fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1)
    (f := fun i : Idx (p.matrices μ) n => Function.eval (address c p d k i.1)) fun _ => measurePreserving_eval _ _

/-! A closed cone never follows a carry. Its paths are bounded by the
    representative op count, independently of the rest of the schedule. -/

abbrev Values (n : ℕ) := Key → Fin n → ℝ

variable (y : ℕ → ℝ) (W : Draw c p d μ n)

def env (F : Values n) (g : GOp) (k : ℕ) (t : Valued) : Env ℝ :=
  {envOf (inputCut c).body p μ y (view W k) g t with
    input := fun j xs => match g.ins[j]? with
      | some u => if produced c u then
          coord (F (source c d g k u)) (coordWith (axAt (inputCut c).body g t) Ax.width (inLabels t j) xs)
        else (μ.feature u).value (coordWith (axAt (inputCut c).body g t) Ax.fixed (inLabels t j) xs)
      | none => 0}

/-- Use the decoded DAG (not the compiler's Fold lowering). Leave the
    carried states and updates arbitrary, including the actual trace. -/
def forward (ports : Values n) : ℕ → Values n
  | 0 => 0
  | h + 1 => fun (u,k) i =>
    match c.ops.find? (·.out == u) with
    | some a =>
      if a.stream.isSome then ports (u,k) i else
        match decoded a with
        | some t => t.eval (env y W (forward ports h) a k t) (outCoord (inputCut c).body a t i)
        | none => 0
    | none => 0

def values (ports : Values n) := forward y W ports c.ops.length

def Closed (c : Cert) (p : Prog) (s : Slice) : Prop := closed c p s = true

def HasRow (p : Prog) (u : String) : Prop :=
  (p.rows.any fun r => r.tensor == u && !r.backward) = true

theorem Closed.atOp (h : Closed c p s) (hg : g ∈ c.ops) :
    ((block c g.out).isSome = true ∨ members (c.streams.flatMap (·.own)) (g.param.getD "") = false) ∧
    (s.read g.out = true → g.stream = none ∧
      ∀ u ∈ g.ins, start c u = none ∧ s.read u = true ∧
        (produced c u = true → HasRow p u) ∧ (block c u = none ∨ block c u = block c g.out)) := by
  have ho := List.all_eq_true.mp h g hg
  simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.all_eq_true, Option.isNone_iff_eq_none,
    beq_iff_eq] at ho
  refine ⟨ho.1, fun hf => ?_⟩
  obtain ⟨hs,hi⟩ := ho.2.resolve_left (by simp [hf])
  refine ⟨hs, fun u hu => ?_⟩
  obtain ⟨⟨⟨ht,hfu⟩,hp⟩,hm⟩ := hi u hu
  refine ⟨by simpa [start, List.find?_eq_none] using ht,hfu,fun hpr => ?_,hm⟩
  have hr := hp.resolve_left (by simpa [produced, List.any_eq_true] using hpr)
  simpa [HasRow, List.any_eq_true, and_assoc, and_left_comm, and_comm] using hr

theorem producer (hc : compile c = .ok p) {i : ℕ} (hi : c.ops[i]? = some g) :
    c.ops.find? (·.out == g.out) = some g := by
  cases h : c.ops.find? (·.out == g.out) with
  | none => exact absurd (List.find?_eq_none.mp h g (List.mem_of_getElem? hi)) (by simp)
  | some a =>
    obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp (List.mem_of_find?_eq_some h)
    obtain rfl := out_idx_inj (compile_spec hc).2.1 hj hi (by simpa using List.find?_some h)
    exact hj.symm.trans hi

/-! Locality of the draw projection. A shared producer can feed a reader
    in any layer. The initial vectors are matrix row sums, not extra laws. -/

theorem shared_draw {q : String} (hq : q ∉ c.streams.flatMap (·.own)) (k l : ℕ)
    {m : ℕ} (hm : (p.mats ++ p.vecs)[m]? ≠ some q →
      (p.mats ++ p.vecs)[m]? = none) (h : m < p.matrices μ) :
    blk (view W k) ⟨m,h⟩ = blk (view W l) ⟨m,h⟩ := by
  have hs : ∀ a, slot c p a m = 0 := by
    intro a
    by_cases he : (p.mats ++ p.vecs)[m]? = some q
    · simp [slot, he, hq]
    · simp [slot, hm he]
  funext i j
  simp [blk, view, address, hs]

theorem shared_col {q : String} (hq : q ∉ c.streams.flatMap (·.own)) (k l : ℕ)
    {a : ℕ} (ha : a < p.vecs.length + μ.dOut) (he : p.vecs[a]? ≠ some q → p.vecs[a]? = none)
    (i : Fin n) : coord (p.exec p.zeroVec μ (view W k) i) a = coord (p.exec p.zeroVec μ (view W l) i) a := by
  cases hz : p.zeroVec a with
  | true => rw [p.exec_zero μ _ ha hz, p.exec_zero μ _ ha hz]
  | false =>
    have hm : p.mats.length + a < p.matrices μ := by unfold Prog.matrices; omega
    have col (j : ℕ) : coord (p.exec p.zeroVec μ (view W j) i) a =
        Ops.linear (1 / Real.sqrt n) (blk (view W j) ⟨_,hm⟩) (fun _ => 1) i :=
      (p.tape p.zeroVec μ.dOut).row_vec μ (view W j) (p.stage_vec μ.dOut ha hz) hm i
    rw [col k,col l,shared_draw W hq k l (by
      rw [List.getElem?_append_right (Nat.le_add_right ..), Nat.add_sub_cancel_left]
      exact he) hm]

theorem shared_param (h : Closed c p s) (hg : g ∈ c.ops) (hb : block c g.out = none)
    (k l : ℕ) (t : Valued) (ls xs : List ℕ) :
    paramAt (inputCut c).body p μ y (view W k) g t ls xs = paramAt (inputCut c).body p μ y (view W l) g t ls xs := by
  let q := g.param.getD ""
  have hq : q ∉ c.streams.flatMap (·.own) := by
    simpa [hb,q] using (h.atOp hg).1
  have hsq : p.square μ (view W k) q = p.square μ (view W l) q := by
    funext i j
    unfold Prog.square
    split
    · rename_i hq'
      exact congrFun (congrFun (shared_draw W hq k l (fun hn => absurd (by
        rw [List.getElem?_append_left (List.idxOf_lt_length_iff.mpr hq'.1)]
        simp [hq'.1]) hn) hq'.2) i) j
    · rfl
  have hv : p.vector p.zeroVec μ (view W k) q = p.vector p.zeroVec μ (view W l) q := by
    funext i
    unfold Prog.vector
    split
    · rename_i hv
      exact shared_col W hq k l ((List.idxOf_lt_length_iff.mpr hv).trans_le (Nat.le_add_right ..))
        (by simp [hv]) i
    · rfl
  have hr : p.readRows p.zeroVec μ (view W k) = p.readRows p.zeroVec μ (view W l) := by
    funext r i
    exact shared_col W hq k l (Nat.add_lt_add_left r.isLt _) (by simp) i
  have hcol : p.column μ (view W k) q = p.column μ (view W l) q := by
    funext r i
    unfold Prog.column
    split
    · rename_i he
      exact shared_col W hq k l ((List.getElem?_eq_some_iff.mp he).1.trans_le (Nat.le_add_right ..))
        (fun h => absurd he h) i
    · rfl
  have hblk : p.blockAt μ (view W k) q = p.blockAt μ (view W l) q := by
    funext r i j
    unfold Prog.blockAt
    split
    · rename_i hb
      exact congrFun (congrFun (shared_draw W hq k l (fun hn => absurd (by
        rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hb.2.2.2).1]
        exact hb.2.2.2) hn) hb.2.2.1) ⟨i, hb.1⟩) ⟨j, hb.2.1⟩
    · rfl
  have hbo : p.blockOf μ (view W k) q = p.blockOf μ (view W l) q := by
    funext xs
    unfold Prog.blockOf
    split <;> simp only [hblk]
  unfold paramAt
  dsimp only [q] at hsq hv hcol hbo
  simp only [hsq,hv,hr,hcol,hbo]

/-- The projection at an arbitrary layer may be used for a shared row. -/
def Same (c : Cert) (u : String) (k l : ℕ) := k = l ∨ block c u = none

theorem env_eq (hc : compile c = .ok p) (h : Closed c p s) (hg : g ∈ c.ops) (hf : s.read g.out = true)
    (F : Values n) (k l : ℕ) (hl : Same c g.out k l) (t : Valued)
    (hF : ∀ u ∈ g.ins, produced c u = true → s.read u = true → HasRow p u →
      ∀ a, Same c u a l → F (u,a) = p.val p.zeroVec (modelAt c p μ y n) (view W l) u false) :
    env y W F g k t = envOf (inputCut c).body p μ y (view W l) g t := by
  have he : ∀ ls xs, paramAt (inputCut c).body p μ y (view W k) g t ls xs = paramAt (inputCut c).body p μ y (view W l) g t ls xs := by
    rcases hl with rfl | hb
    · exact fun _ _ => rfl
    · exact shared_param y W h hg hb k l t
  unfold env envOf
  dsimp only
  simp only [he]
  congr 1
  funext j xs
  cases hu : g.ins[j]? with
  | none => rfl
  | some u =>
    by_cases hp : produced c u = true
    · have hm := List.mem_of_getElem? hu
      obtain ⟨hs,hf',hr,ho⟩ := ((h.atOp hg).2 hf).2 u hm
      have ih := hF u hm hp hf' (hr hp)
      have hpb : produced (inputCut c).body u = true := by
        obtain ⟨a,ha,he⟩ := List.any_eq_true.mp hp
        exact List.any_eq_true.mpr ⟨a, compile_row_body hc ha (by rw [beq_iff_eq.mp he]; exact hr hp), he⟩
      obtain ⟨e, he⟩ := compile_row_wire hc (hr hp)
      have hk := congrArg Model.κ ((compile_sound hc).gauge μ y n)
      simp only [modelAt, Model.scaleκ, Model.rescale] at hk
      simp only [hp,hpb,ite_true,he,modelAt, Model.scaleκ, Model.rescale]
      rw [hk]
      congr 1
      unfold source
      rw [hs]
      cases hb : block c u with
      | none => exact ih _ (Or.inr hb)
      | some a =>
        have ha : block c g.out = some a := (ho.resolve_left (by simp [hb])).symm.trans hb
        have hkl := Or.resolve_right hl (by simp [ha])
        simp only [ha, ite_true]
        exact ih _ (Or.inl hkl)
    · have hpb : produced (inputCut c).body u ≠ true := by
        intro hbad
        obtain ⟨a,ha,he⟩ := List.any_eq_true.mp hbad
        exact hp (List.any_eq_true.mpr ⟨a,(Inputs.body_sublist c).subset ha,he⟩)
      simp [hp,hpb]

theorem forward_eq (ports : Values n) (hc : compile c = .ok p) (h : Closed c p s) (hn : 0 < n) {fuel i : ℕ}
    (hi : c.ops[i]? = some g) (ht : i < fuel) (hf : s.read g.out = true) (hr : HasRow p g.out)
    (k l : ℕ) (hl : Same c g.out k l) :
    forward y W ports fuel (g.out,k) = p.val p.zeroVec (modelAt c p μ y n) (view W l) g.out false := by
  induction fuel generalizing i g k l with
  | zero => omega
  | succ fuel ih =>
    have hg := List.mem_of_getElem? hi
    funext x
    obtain ⟨t,ht',he⟩ := compile_forward hc μ y hn (view W l) hg x hr
    have hs := ((h.atOp hg).2 hf).1
    have hd : decoded g = some t := by
      unfold termOf at ht'
      cases hd : decoded g with
      | none => simp [hd] at ht'
      | some a =>
        simp only [hd, Option.bind_some, iteration, hs, Option.isSome_none, Bool.false_and,
          Bool.false_eq_true, ite_false] at ht'
        split at ht' <;> first | contradiction | exact ht'
    refine Eq.trans ?_ he.symm
    simp only [forward, producer hc hi, hs, Option.isSome_none, Bool.false_eq_true, ite_false, hd]
    have henv := env_eq y W hc h hg hf (forward y W ports fuel) k l hl t (by
      intro u hu hp hfu hru a ha
      obtain ⟨j,hj,b,hb,rfl⟩ := topological hc hi hu hp
      exact ih hb (by omega) hfu hru a l ha)
    rw [henv]

variable {i k : ℕ}

/-- At every width, LP point and draw, changing even all the stream ports
    cannot change the forward value at a marked occurrence. -/
theorem mark_eq (hc : compile c = .ok p) (hs : c.streams.isEmpty = false)
    (hg : c.ops[i]? = some g) (hi : (limitOps c .forward)[i]? = some true) (ports : Values n) (k : ℕ) :
    values y W ports (g.out,k) = p.val p.zeroVec (modelAt c p μ y n) (view W k) g.out false := by
  by_cases hn : 0 < n
  case neg => exact funext fun x => absurd x.isLt (by omega)
  obtain ⟨-, -, a, ha, -, he⟩ := limitOps_marked hc hi
  have haeq : a = g := Option.some.inj (ha.symm.trans hg)
  subst a
  simp only [eligible, slice, hs, Bool.false_eq_true, ite_false] at he
  split at he
  case isFalse => contradiction
  rename_i hcl
  obtain ⟨-, -, a, r, _, ha, hfind, -⟩ := limitOps_row hc hi
  have haeq : a = g := Option.some.inj (ha.symm.trans hg)
  subst a
  have hmatch := List.find?_some hfind
  have hr : HasRow p g.out :=
    List.any_eq_true.mpr ⟨r, List.mem_of_find?_eq_some hfind, hmatch⟩
  exact forward_eq y W ports hc hcl hn hg (List.getElem?_eq_some_iff.mp hg).1 he hr k k (Or.inl rfl)

theorem at_solution (u : String) (V : Idx (p.matrices μ) n → ℝ) :
    p.val p.zeroVec (modelAt c p μ (solved c) n) V u false = p.val p.zeroVec μ V u false := by
  have hh : (fun q => gaugeGain c p (solved c) n q * μ.κ q) = μ.κ := by
    funext q
    simp [gaugeGain]
  unfold modelAt Model.scaleκ
  rw [hh]
  rfl

def rescale (t : ℕ → ℕ → ℝ) (V : Draw c p d μ n) : Draw c p d μ n :=
  fun u a => t u.1 a * V u a

/-- Independently rescale each slot and copy. A local draw uses the
    layer's factor; every occurrence of a tied draw uses copy zero's factor.
    The projected law always holds; pointwise product gains require a scaling chain. -/
theorem mark_gauge (hc : compile c = .ok p) (hs : c.streams.isEmpty = false)
    (hg : c.ops[i]? = some g) (hk : k ∈ layers c d g.out)
    (hi : (limitOps c .forward)[i]? = some true) :
    ∃ j < p.forward, p.gSlot j = true ∧
      (∀ ν : Model, (Continuous fun q : Fin ν.dOut → ℝ => ν.loss q) →
        ∀ (t : ℕ → ℕ → ℝ) n, p.forwardLaw ν (fun m => t m (slot c p k m)) n j g.out) ∧
      (p.atInit.scales j = true → ∀ (t : ℕ → ℕ → ℝ), (∀ q a, 0 < t q a) →
      ∀ (n : ℕ) (W : Draw c p d μ n) (before after : Values n) (x : Fin n),
        values (solved c) (rescale t W) after (g.out,k) x =
          p.atInit.gain (fun m => t m (slot c p k m)) j * values (solved c) W before (g.out,k) x) := by
  obtain ⟨a,_,j,ha,-,-,hj,hslot,hlaw,hgain⟩ := limitOps_gauge hc hi
  have haeq : a = g := Option.some.inj (ha.symm.trans hg)
  subst a
  refine ⟨j,hj,hslot,fun ν hν t => hlaw ν hν (fun m => t m (slot c p k m)),
    fun hh t ht n V before after x => ?_⟩
  have eq (U : Draw c p d μ n) (v : Values n) :
      values (solved c) U v (g.out,k) = p.val p.zeroVec μ (view U k) g.out false :=
    (mark_eq (solved c) U hc hs hg hi v k).trans (at_solution ..)
  have ho : (g,k) ∈ unroll c d :=
    List.mem_flatMap.mpr ⟨g,List.mem_of_getElem? hg,List.mem_map.mpr ⟨k,hk,rfl⟩⟩
  rw [eq,eq]
  simp only [← address_eq ho]
  exact hgain hh μ (fun m => t m (address c p d k m)) (fun m => ht _ _) n (view V k) x

/-- At every depth and layer, a marked forward value has positive
    limiting mean square, even with arbitrary draw-dependent stream ports. -/
theorem mark_sound (hc : compile c = .ok p) (hs : c.streams.isEmpty = false)
    (hg : c.ops[i]? = some g) (hi : (limitOps c .forward)[i]? = some true)
    (hμ : μ.Proved c) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {m : ℕ} (hI : RateIdeal I m) (d : Depth) :
    FixedSizes c ∧ ∃ L : ℝ, 0 < L ∧ ∀ k ∈ layers c d g.out, ∀ ports : ∀ n, Draw c p d μ n → Values n,
      CvI I (law c p d μ) (fun n V => (∑ x, values (solved c) V (ports n V) (g.out,k) x ^ 2) / n) L := by
  obtain ⟨a,ha,L,hL,hcv⟩ := limitOps_sound hc hi μ hμ hκ hI
  have haeq : a = g := Option.some.inj (ha.symm.trans hg)
  subst a
  have hp := view_preserving c p d μ
  refine ⟨(compile_width hc).2,L,hL,fun k _ ports => CvI.congr (fun n V => ?_) (CvI.transport hI.toRateClosed
    (fun n => (hp n k).measurable) (fun n => (hp n k).map_eq) hcv)⟩
  have eq : values (solved c) V (ports n V) (g.out,k) = p.val p.zeroVec μ (view V k) g.out false :=
    (mark_eq (solved c) V hc hs hg hi (ports n V) k).trans (at_solution ..)
  rw [eq]

end TensorEngine.Core.Netsor.Stream
