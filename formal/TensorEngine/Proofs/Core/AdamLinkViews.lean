/- Compile index arithmetic as constant code. The radix rule enforces
   *which digit* grows, not just volume. A repeat is a broadcast followed
   by a radix; rotate-half uses ordinary rolls and coordinate predicates. -/
import TensorEngine.Proofs.Core.AdamLinkLayout

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Term

variable {S : ℕ} {k : Kernel} {q : Query k S} {C : Coords q}
  {ls axes : List ℕ} {act : Action}

theorem size_fixed {s : Size} (hs : fixedSize k s) (p : At S) :
    s.eval (ext p k) = s.eval (fun l => count S (k.axes l)) := by
  induction s <;> simp [fixedSize] at hs
  · rfl
  · rw [Size.eval, Size.eval,(little hs p).1]
  all_goals rename_i a b ha hb; rw [Size.eval, Size.eval,ha hs.1,hb hs.2]

theorem ix_fixed {e : Ix} (he : fixedIx k e) (h : Aligned C e.labels) :
    ∃ r, ∀ w, e.eval (ext w.p k) (C w) = r := by
  induction e with
  | coord l =>
    obtain ⟨a,ha⟩ := (h l List.mem_cons_self).fixed he
    exact ⟨a,fun w => by rw [Ix.eval,ha]⟩
  | lit i => exact ⟨i,fun _ => rfl⟩
  | size l => exact ⟨count S (k.axes l),fun w => by rw [Ix.eval,(little he _).1]⟩
  | table data i ih =>
    obtain ⟨a,ha⟩ := ih he h
    simp only [Ix.eval,ha]
    exact ⟨_,fun _ => rfl⟩
  | floor32 e r ih =>
    obtain ⟨a,ha⟩ := ih he h
    exact ⟨floorMul32 a r,fun w => by rw [Ix.eval,ha]⟩
  | bin op a b ih jh =>
    simp only [fixedIx,Bool.and_eq_true] at he
    obtain ⟨u,hu⟩ := ih he.1 (h.sub fun _ hl => List.mem_append_left _ hl)
    obtain ⟨v,hv⟩ := jh he.2 (h.sub fun _ hl => List.mem_append_right _ hl)
    exact ⟨op.apply u v,fun w => by rw [Ix.eval,hu,hv]⟩

private lemma flat_offset {n : ℕ} (h : Aligned C ls) (vol : volume k ls = some n) :
    ∃ i < n, ∀ w, flat (ext w.p k) ls (ls.map (C w)) = w.p.i.val*n+i := by
  unfold volume at vol
  split at vol
  · rename_i a
    split at vol <;> try contradiction
    rename_i d ha
    obtain rfl := Option.some.inj vol
    obtain ⟨i,hi,he⟩ := h a (by simp)
    exact ⟨i,by simpa [ha,count] using hi,fun w => by simp [flat,he,ha,offset]⟩
  · rename_i a b
    split at vol <;> try contradiction
    rename_i u d ha hb
    split at vol <;> try contradiction
    obtain rfl := Option.some.inj vol
    obtain ⟨i,hi,he⟩ := h a (by simp)
    obtain ⟨j,hj,hf⟩ := h b (by simp)
    simp only [ha,hb,count] at hi hj
    exact ⟨i*d+j,pack_lt hi hj,fun w => by
      simp [flat,he,hf,ha,hb,offset,ext,Nat.add_mul,Nat.mul_assoc,Nat.add_assoc]⟩
  · contradiction

private lemma digits_offset {n i : ℕ} (vol : volume k axes = some n) (hi : i < n) :
    Aligned (fun w => (C w).put axes (digits (ext w.p k) axes (w.p.i.val*n+i))) axes := by
  unfold volume at vol
  split at vol
  · rename_i a
    split at vol <;> try contradiction
    rename_i d ha
    obtain rfl := Option.some.inj vol
    intro l hl
    obtain rfl := List.mem_singleton.mp hl
    exact ⟨i,by simpa [ha,count] using hi,fun w => by simp [Coord.put,digits,ha,offset]⟩
  · rename_i a b
    split at vol <;> try contradiction
    rename_i u d ha hb
    split at vol <;> try contradiction
    rename_i hd
    obtain rfl := Option.some.inj vol
    have ne : a ≠ b := by rintro rfl; rw [ha] at hb; contradiction
    intro l hl
    rcases List.mem_cons.mp hl with rfl|hl
    · refine ⟨i/d,by simpa [ha,count] using (Nat.div_lt_iff_lt_mul hd).mpr hi,fun w => ?_⟩
      simp [digits,ext,hb,ha,Coord.put,Coord.set,offset,ne,← Nat.mul_assoc]
      rw [Nat.add_comm _ i, Nat.add_mul_div_right _ _ hd,Nat.add_comm]
    · obtain rfl := List.mem_singleton.mp hl
      exact ⟨i%d,by simpa [hb,count] using Nat.mod_lt i hd,fun w => by
        simp [digits,ext,hb,Coord.put,Coord.set,offset,← Nat.mul_assoc]⟩
  · contradiction

private lemma index_local (hm : motion k axes act) (h : Aligned C act.reads) (fl : Bool) :
    ∃ xs : World q → List ℕ,
      (∀ w, act.index (ext w.p k) fl axes (act.reads.map (C w)) = some (xs w)) ∧
      Aligned (fun w => (C w).put axes (xs w)) axes := by
  unfold motion at hm
  split at hm
  · exact ⟨fun _ => [],fun _ => rfl,fun _ he => nomatch he⟩
  · rename_i i j s tile
    simp only [Bool.and_eq_true] at hm
    obtain ⟨a,ha⟩ := (h j List.mem_cons_self).fixed hm.1.2
    let d := count S (k.axes i)
    let r := ((↑a : ℤ) - (s.eval (fun l => count S (k.axes l))).getD 0).fmod d
    have hd : 0 < d := little_pos q hm.1.1
    have hr : 0 ≤ r ∧ r < (d : ℤ) := by
      unfold r
      rw [Int.fmod_eq_emod_of_nonneg _ (by omega)]
      exact ⟨Int.emod_nonneg _ (by omega),Int.emod_lt_of_pos _ (by omega)⟩
    refine ⟨fun _ => [r.toNat],fun w => ?_,?_⟩
    · simp only [Action.index,Action.reads,List.map_cons,List.map_nil,List.headD_cons,ha,
        size_fixed hm.2,(little hm.1.1 w.p).1]
      change (natOf? r).map _ = _
      simp [natOf?,hr.1]
    · intro l hl
      obtain rfl := List.mem_singleton.mp hl
      exact ⟨r.toNat,by change _ < d; omega,fun w => by simp [Coord.put,(little hm.1.1 w.p).2]⟩
  · rename_i ins outs
    simp only [Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at hm
    obtain ⟨⟨rfl,hv⟩,he⟩ := hm
    obtain ⟨n,hn⟩ := Option.isSome_iff_exists.mp hv
    obtain ⟨i,hi,hf⟩ := flat_offset (ls := outs) h (he.symm.trans hn)
    refine ⟨fun w => digits (ext w.p k) _ (w.p.i.val*n+i),fun w => ?_,digits_offset hn hi⟩
    rw [Action.index,Action.reads,hf]
  · contradiction

theorem pull_local {t : Valued} {n a : ℕ} (h : Aligned C ls) (hm : motion k axes act)
    (hr : ∀ l ∈ act.reads, l ∈ ls) (ha : ∀ l ∈ t.labelsOf a, l ∈ axes ∨ l ∈ ls) :
    ∃ B : Coords q, (∀ w, t.pull (ext w.p k) n a axes act (C w) = some (B w)) ∧
      Aligned B (t.labelsOf a) := by
  obtain ⟨xs,hx,hs⟩ := index_local hm (h.sub hr) (t.flipOf n)
  let B := fun w => (C w).put axes (xs w)
  have he : Aligned B (t.labelsOf a) := by
    intro l hl
    by_cases hm' : l ∈ axes
    · exact hs l hm'
    obtain ⟨u,hu,eq⟩ := h l ((ha l hl).resolve_left hm')
    exact ⟨u,hu,fun w => by unfold B; rw [Coord.put_not_mem _ hm',eq]⟩
  refine ⟨B,fun w => ?_,he⟩
  rw [Valued.pull,hx,Option.bind_some,ite_eq_left]
  exact List.all_eq_true.mpr fun l hl => decide_eq_true (Stable.lt (he l hl) w)

end TensorEngine.Core.AdamCompile.Link
