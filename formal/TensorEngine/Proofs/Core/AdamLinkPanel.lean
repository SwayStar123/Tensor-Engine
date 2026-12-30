/- Root indexing and full tensor pairing, with no row hypothesis about
   the perturbation or the cotangent. -/
import TensorEngine.Proofs.Core.AdamLinkLayout
import TensorEngine.Proofs.Blocks.Embed

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Term Programs Blocks Finset

variable {S : ℕ} {k : Kernel} {q : Query k S} {ls : List ℕ} {s : Shape}

def loc (p : At S) (s : Shape) (ls : List ℕ) (u a : ℕ) : Coord :=
  Coord.put (fun _ => 0) ls (index p s u a)

lemma loc_ok (p : At S) (h : fits k s ls) (hn : ls.Nodup) (u : Fin S) (a : Fin (s.channels S)) :
    ls.map (loc p s ls u a) = index p s u a ∧
      ∀ l ∈ ls, loc p s ls u a l < ext p k l := by
  unfold fits at h
  split at h <;> simp only [decide_eq_true_eq,Bool.false_eq_true] at h
  · obtain ⟨hb,ht,hr,_⟩ := h
    simp at hn
    simp [loc,Coord.put,index,Coord.set,hn,ext,hb,ht,hr]
    exact pack_lt p.i.isLt a.isLt
  · obtain ⟨hb,ht,hr,hc,_,hd⟩ := h
    simp at hn
    simp [loc,Coord.put,index,Coord.set,hn,ext,hb,ht,hr,hc,
      pack_lt p.i.isLt ((Nat.div_lt_iff_lt_mul hd).mpr a.isLt),Nat.mod_lt _ hd]
  · obtain ⟨hb,ht,hk,hr,hh⟩ := h
    simp at hn
    simp [loc,Coord.put,index,Coord.set,hn,ext,hb,ht,hr,hk,
      (Nat.div_lt_iff_lt_mul hh).mpr a.isLt,pack_lt p.i.isLt (Nat.mod_lt a.val hh)]

lemma loc_aligned (h : fits k s ls) (hn : ls.Nodup) (u : Fin S) (a : Fin (s.channels S)) :
    Aligned (fun w : World q => loc w.p s ls u a) ls := by
  intro l hl
  unfold fits at h
  split at h <;> simp only [decide_eq_true_eq,Bool.false_eq_true] at h
  · obtain ⟨hb,ht,hr,_⟩ := h
    simp at hn
    simp at hl
    rcases hl with rfl|rfl|rfl
    · exact ⟨0,by simp [hb,count],fun w => by simp [loc,Coord.put,index,Coord.set,hn,hb,offset]⟩
    · exact ⟨u,by simp [ht,count],fun w => by simp [loc,Coord.put,index,Coord.set,hn,ht,offset]⟩
    · exact ⟨a,by rw [hr]; exact a.isLt,fun w => by simp [loc,Coord.put,index,Coord.set,hr,offset]⟩
  · rename_i H d b t r c
    obtain ⟨hb,ht,hr,hc,_,hd⟩ := h
    simp at hn hl
    rcases hl with rfl|rfl|rfl|rfl
    · exact ⟨0,by simp [hb,count],fun w => by simp [loc,Coord.put,index,Coord.set,hn,hb,offset]⟩
    · exact ⟨u,by simp [ht,count],fun w => by simp [loc,Coord.put,index,Coord.set,hn,ht,offset]⟩
    · exact ⟨a.val/d,by rw [hr]; exact (Nat.div_lt_iff_lt_mul hd).mpr a.isLt,fun w => by
        simp [loc,Coord.put,index,Coord.set,hn,hr,offset]⟩
    · exact ⟨a.val%d,by rw [hc]; exact Nat.mod_lt _ hd,fun w => by simp [loc,Coord.put,index,Coord.set,hc,offset]⟩
  · rename_i H b t v r
    obtain ⟨hb,ht,hk,hr,hh⟩ := h
    simp at hn hl
    rcases hl with rfl|rfl|rfl|rfl
    · exact ⟨0,by simp [hb,count],fun w => by simp [loc,Coord.put,index,Coord.set,hn,hb,offset]⟩
    · exact ⟨u,by simp [ht,count],fun w => by simp [loc,Coord.put,index,Coord.set,hn,ht,offset]⟩
    · exact ⟨a.val/H,by rw [hk]; exact (Nat.div_lt_iff_lt_mul hh).mpr a.isLt,fun w => by
        simp [loc,Coord.put,index,Coord.set,hn,hk,offset]⟩
    · exact ⟨a.val%H,by rw [hr]; exact Nat.mod_lt _ hh,fun w => by simp [loc,Coord.put,index,Coord.set,hr,offset]⟩

def At.atRow (p : At S) (b : Fin p.batches) (i : Fin p.rows) := {p with b,i}

private lemma fp {n d : ℕ} (i : Fin n) (j : Fin d) : (finProdFinEquiv (i,j)).val = i.val*d+j.val := by
  change j.val+d*i.val = _
  ring

theorem box_panel (p : At S) (h : fits k s ls) (F : Tensor ℝ) :
    boxSum (ext p k) ls F (fun _ => 0) =
      ∑ b : Fin p.batches, ∑ u : Fin S, ∑ i : Fin p.rows, ∑ a : Fin (s.channels S),
        F (loc (p.atRow b i) s ls u a) := by
  unfold fits at h
  split at h <;> simp only [decide_eq_true_eq,Bool.false_eq_true] at h
  · obtain ⟨hb,ht,hr,_⟩ := h
    simp only [boxSum,ext,hb,ht,hr,oneSum,loc,At.atRow,Coord.put,index,Shape.channels,
      List.headD_cons,List.tail_cons]
    simp_rw [sum_flat,fp]
    rfl
  · obtain ⟨hb,ht,hr,hc,_,hd⟩ := h
    rw [Shape.channels]
    simp only [boxSum,ext,hb,ht,hr,hc,oneSum,loc,At.atRow,Coord.put,index,
      List.headD_cons,List.tail_cons]
    simp only [sum_flat,fp,div_addr hd,mod_addr]
  · obtain ⟨hb,ht,hk,hr,hh⟩ := h
    rw [Shape.channels]
    simp only [boxSum,ext,hb,ht,hr,hk,oneSum,loc,At.atRow,Coord.put,index,
      List.headD_cons,List.tail_cons]
    simp only [sum_flat,fp,div_addr hh,mod_addr]
    refine sum_congr rfl fun b _ => sum_congr rfl fun u _ => ?_
    rw [sum_comm]

end TensorEngine.Core.AdamCompile.Link
