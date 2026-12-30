/- Finite sums, means and arbitrary Ein lists. leaveOut retains order
   and multiplicity, even if an SSA address occurs more than once. -/
import TensorEngine.Proofs.Core.AdamLinkLayout

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Term

variable {S : ℕ} {k : Kernel} {q : Query k S} {C : Coords q}
  {ls over : List ℕ} {ε : ℝ} {a : Grade}

lemma box {P : (World q → ℝ) → Prop}
    (add : ∀ {n : ℕ} (f : Fin n → World q → ℝ), (∀ i, P (f i)) → P (fun w => ∑ i, f i w))
    (h : Aligned C ls) (hs : over.all k.small) (f : World q → Tensor ℝ)
    (hf : ∀ B : Coords q, Aligned B (ls ++ over) → P (fun w => f w (B w))) :
    P (fun w => boxSum (ext w.p k) over (f w) (C w)) := by
  induction over generalizing ls C with
  | nil => exact hf C (by simpa)
  | cons l over ih =>
    simp only [List.all_cons,Bool.and_eq_true] at hs
    simp only [boxSum, (little hs.1 _).1,oneSum]
    apply add
    intro i
    apply ih (h.set hs.1 i.isLt) hs.2
    exact fun B hB => hf B (hB.sub (by simp; grind))

lemma reduce (h : Aligned C ls) (hs : over.all k.small) (x : World q → Coord → Jet)
    (hx : ∀ B : Coords q, Aligned B (ls ++ over) → Good ε (fun w => x w (B w)) a)
    (ha : a.reg) (mean : Bool) :
    Good ε (fun w =>
      let N := if mean then (Valued.count (ext w.p k) over : ℝ) else 1
      ⟨boxSum (ext w.p k) over (fun c => (x w c).x) (C w) / N,
       boxSum (ext w.p k) over (fun c => (x w c).d) (C w) / N,true⟩)
       (if a == .nn then .nn else .plain) := by
  have hn (w : World q) : Valued.count (ext w.p k) over =
      Valued.count (fun l => count S (k.axes l)) over := by
    unfold Valued.count
    rw [List.map_congr_left (l := over) (f := ext w.p k)
      (g := fun l => count S (k.axes l)) fun i hi => (little (List.all_eq_true.mp hs i hi) _).1]
  simp only [hn]
  let d : ℝ := if mean then (Valued.count (fun l => count S (k.axes l)) over : ℝ) else 1
  let v := fun (w : World q) c => (x w c).x
  let u := fun (w : World q) c => (x w c).d
  have hr := box (P := R) R.sum h hs v (fun B hB => ((hx B hB).reg ha).val)
  have hd := box (P := D) D.sum h hs u (fun B hB => ((hx B hB).reg ha).der)
  by_cases he : a = .nn
  · subst a
    simp only [beq_self_eq_true,ite_true]
    refine ⟨⟨hr.div d,hd.div d,fun _ => rfl⟩,fun w => div_nonneg ?_ (show 0 ≤ d by unfold d; split <;> positivity)⟩
    exact box (P := fun f => ∀ w, 0 ≤ f w)
      (fun f hf _ => Finset.sum_nonneg fun i _ => hf i _) h hs v
      (fun B hB => (show _ ∧ ∀ w, 0 ≤ (x w (B w)).x from hx B hB).2) w
  · simp only [beq_iff_eq,he,ite_false]
    exact ⟨hr.div d,hd.div d,fun _ => rfl⟩

lemma peak (h : Aligned C ls) {l : ℕ} (hs : k.small l) (x : World q → Tensor ℝ)
    (hx : ∀ B : Coords q, Aligned B (ls ++ [l]) → R (fun w => x w (B w))) :
    R (fun w => boxMax (ext w.p k) [l] (x w) (C w)) := by
  have H (i : ℕ) (hi : i < count S (k.axes l)) :=
    hx _ ((h.set hs hi).sub (by simp; grind))
  have aux (u : List ℕ) (hu : ∀ i ∈ u, i < count S (k.axes l)) (g : World q → ℝ) (hg : R g) :
      R (fun w => (u.map fun i => x w ((C w).set l i)).foldl Max.max (g w)) := by
    induction u generalizing g with
    | nil => exact hg
    | cons i u ih =>
      exact ih (fun j hj => hu j (List.mem_cons_of_mem _ hj)) _ (hg.max (H _ (hu _ List.mem_cons_self)))
  simp only [boxMax,(little hs _).1]
  exact aux _ (fun _ hi => List.mem_range.mp hi) _ (H 0 (little_pos q hs))

lemma masked_peak (h : Aligned C ls) {l : ℕ} (hs : k.small l) (x : World q → Coord → Jet)
    (hx : ∀ B : Coords q, Aligned B (ls ++ [l]) → Visible (fun w => x w (B w))) :
    R (fun w => (Jet.visibleMax (fun i => x w ((C w).set l i)) (List.range (ext w.p k l))).getD 0) := by
  let Y := fun (w : World q) (i : ℕ) => x w ((C w).set l i)
  have aux (js : List ℕ) (hj : ∀ j ∈ js, j < count S (k.axes l)) :
      (∀ w, Jet.visibleMax (Y w) js = none) ∨
      ∃ g, R g ∧ ∀ w, Jet.visibleMax (Y w) js = some (g w) := by
    induction js with
    | nil => exact Or.inl (fun _ => rfl)
    | cons i js ih =>
      have u : Visible (fun w => Y w i) := hx _
        ((h.set hs (hj i List.mem_cons_self)).sub (by simp; grind))
      obtain ⟨b,hb⟩ := u.on
      simp only [Jet.visibleMax,hb]
      specialize ih (fun j hm => hj j (List.mem_cons_of_mem _ hm))
      cases b
      · exact ih
      · right
        rcases ih with H|⟨g,hg,H⟩
        · exact ⟨_,u.val,fun w => by simp [H]⟩
        · exact ⟨_,u.val.max hg,fun w => by simp [H]⟩
  change R (fun w => (Jet.visibleMax (Y w) (List.range (ext w.p k l))).getD 0)
  simp only [(little hs _).1]
  rcases aux (List.range (count S (k.axes l))) (fun _ hi => List.mem_range.mp hi) with hh|⟨g,hg,hh⟩
  · simpa only [hh,Option.getD_none] using (show R (fun _ : World q => (0:ℝ)) from R.lit 0)
  · simpa only [hh,Option.getD_some] using hg

section

variable {W : Type} [Scope W]

private lemma prod (args : List ℕ) (v : ℕ → W → ℝ)
    (hv : ∀ i ∈ args, R (v i)) : R (fun w => prodList (args.map (v · w))) := by
  suffices ∀ (u : W → ℝ), R u → R (fun w => (args.map (v · w)).foldl (· * ·) (u w)) from
    this _ (R.lit 1)
  induction args with
  | nil => exact fun _ h => h
  | cons i is ih =>
    exact fun _ h => ih (fun j hj => hv j (List.mem_cons_of_mem _ hj)) _ (h.mul (hv i List.mem_cons_self))

private lemma terms {α : Type} (L : List α) (f : α → W → ℝ)
    (hf : ∀ i ∈ L, D (f i)) : D (fun w => (L.map (f · w)).sum) := by
  induction L with
  | nil => exact D.zero
  | cons a l ih =>
    simp only [List.map_cons,List.sum_cons]
    exact (hf a List.mem_cons_self).add (ih fun i hi => hf i (List.mem_cons_of_mem _ hi))

end

theorem ein (h : Aligned C ls) (hs : over.all k.small) (args : List ℕ) (v : World q → Values)
    (hv : ∀ i ∈ args, ∀ B : Coords q, Aligned B (ls ++ over) → Reg (fun w => v w i (B w))) :
    Reg (fun w =>
      ⟨boxSum (ext w.p k) over (fun c => prodList (args.map fun i => (v w i c).x)) (C w),
       boxSum (ext w.p k) over (fun c => ((leaveOut args).map fun (i,os) =>
         (v w i c).d * prodList (os.map fun a => (v w a c).x)).sum) (C w),true⟩) := by
  constructor
  · apply box (P := R) R.sum h hs
    intro B hB
    exact prod args (fun i w => (v w i (B w)).x) fun i hi => (hv i hi B hB).val
  · apply box (P := D) D.sum h hs
    intro B hB
    refine terms (leaveOut args) (fun u w => (v w u.1 (B w)).d *
      prodList (u.2.map fun a => (v w a (B w)).x)) (fun u hu => ?_)
    have g := Valued.mem_leaveOut hu
    exact (hv _ g.1 B hB).der.mul (prod _ (fun a w => (v w a (B w)).x)
      (fun a h' => (hv a (g.2 a h') B hB).val))
  · exact fun _ => rfl

end TensorEngine.Core.AdamCompile.Link
