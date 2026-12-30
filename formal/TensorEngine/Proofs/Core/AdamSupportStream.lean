/- Normalize each stream by its lookup coefficient. In a gain gradient
   the projection multiplier in the sites is undone in the reverse bank. -/
import TensorEngine.Proofs.Core.AdamSupportMix
import TensorEngine.Proofs.TrainedSupport.ScheduledGain

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : p.Library) {s : ℕ} {i j : p.Key}

structure Streams (i : p.Key) where
  c : ℝ
  pos : 0 < c
  S : p.Pos → (net L).Stream
  lookup : ∀ x, (p.layer (S x).emb.1).op = .lookup
  eq : ∀ s x ξ, val L s i x p.zero ξ = c * (S x).valW p.schedule p.run.steps s ξ

private lemma sum_eq {b : Bool} {u w : p.Key} (op : (p.layer i).op = .add)
    (hu : p.src i b = some u) (hw : p.src i (!b) = some w) (x : p.Pos) (ξ : Noise L) :
    val L s i x p.zero ξ = val L s u x p.zero ξ + val L s w x p.zero ξ := by
  have he : p.code (i,x,p.zero,.value) = .row (plus
      (p.input i (Nat.le_succ _) false x p.zero) (p.input i (Nat.le_succ _) true x p.zero)) := by
    simp only [code, forward]
    split <;> first | rfl | grind
  unfold val
  rw [row L ξ he, plus_eq]
  cases b
  · erw [input_eq L ξ hu, input_eq L ξ hw]
    rfl
  · erw [input_eq L ξ hu, input_eq L ξ hw, add_comm]
    rfl

private lemma lookup_eq (op : (p.layer i).op = .lookup)
    (x : p.Pos) (a : p.Col) (e : a.val = p.run.ids.read x) (ha : a.val < p.fan i) (ξ : Noise L) :
    val L s i x p.zero ξ = coef p i * weight L s (i,a,p.zero) ξ := by
  have he : p.code (i,x,p.zero,.value) = .row (scale (p.layer i).group.scale (total (p.fan i)
      fun j => if j.val = p.run.ids.read x then .vec (i,j,p.zero) else .lit 0)) := by
    simp only [code, forward]
    split <;> first | (simp only [beq_iff_eq]; rfl) | grind
  unfold val
  rw [row L ξ he, scaled, total_eq, sum_eq_single a]
  · rw [ite_eq_left ha, ite_eq_left e]
    rfl
  · intro j _ hj
    have hn : j.val ≠ p.run.ids.read x := fun h => hj (Fin.ext (h.trans e.symm))
    rw [ite_eq_right hn, lit, Rat.cast_zero, ite_self]
  · simp

def Carry.streams (path : Carry p i) : Streams L i := by
  induction path with
  | @seed i op pos ids =>
    have bounds (x : p.Pos) : p.run.ids.read x < p.fan i ∧ p.run.ids.read x < p.cap := by
      have hx : p.run.ids.read x ≤ maxId p :=
        (List.max?_eq_some_iff.mp (List.max?_cons' (x := 0) (xs := List.ofFn p.run.ids.read))).2 _
          (List.mem_cons_of_mem _ (List.mem_ofFn.mpr ⟨x,rfl⟩))
      exact ⟨hx.trans_lt ids.1, hx.trans_lt ids.2⟩
    let id := fun x : p.Pos => (⟨p.run.ids.read x,(bounds x).2⟩ : p.Col)
    let empty : (net L).Mix false :=
      ⟨0,Fin.elim0,Fin.elim0,Fin.elim0,Fin.elim0,fun j => j.elim0⟩
    have free (x : p.Pos) : (net L).vinit (i,id x,p.zero) = none := by
      change p.vstart _ = _
      simp [vstart, op]
    refine ⟨_,coef_pos pos,fun x => ⟨(i,id x,p.zero),free x,empty⟩,fun _ => op,?_⟩
    intro s x ξ
    rw [lookup_eq L op x (id x) rfl (bounds x).1]
    simp [Net.Stream.valW, Net.Mix.outW, empty, weight, P]
  | add op b u w prev write lin _ A =>
    refine ⟨A.c,A.pos,fun x => ⟨(A.S x).emb,(A.S x).free,
      join L (A.S x).writes (forwardMix L lin x p.zero A.c⁻¹)⟩, A.lookup, ?_⟩
    intro s x ξ
    rw [sum_eq L op prev write, A.eq]
    simp only [Net.Stream.valW, join_out, forward_out]
    have := A.pos.ne'
    field_simp
    ring

namespace Norm

variable (N : Norm p i)

def gain (p : Plan) (i : p.Key) : p.Tile := (i,p.zero,p.zero)

include N in
lemma init : (net L).vinit (gain p i) = some (coef p i) := by
  change p.vstart _ = _
  simp [gain, vstart, N.op, coef]

def sites (d : ℝ) : (net L).Sites p.run.steps where
  n := p.run.ids.size
  S := (N.path.streams L).S
  scale := fun t x => d * rms L t i x * (N.path.streams L).c
  gain := gain p i
  base := coef p i
  init := N.init L
  ne := (coef_pos N.pos).ne'

lemma positive {d : ℝ} (hd : 0 < d) (s : ℕ) (x : p.Pos) :
    0 < (N.sites L d).scale s x :=
  mul_pos (mul_pos hd (rms_pos L _ _ _)) (N.path.streams L).pos

lemma norm_eq (hs : s ≤ p.run.steps) (d : ℝ) (x : p.Pos) (ξ : Noise L) :
    d * val L s i x p.zero ξ = (N.sites L d).normW p.schedule s x ξ := by
  have he : p.code (i,x,p.zero,.value) = .row (.mul (.vec (gain p i))
      (.mul (p.inv i x (Nat.lt_succ_self _)) (p.input i (Nat.le_succ _) false x p.zero))) := by
    simp only [code, forward]
    split <;> first | rfl | have := N.op; grind
  unfold val
  erw [row L ξ he, mul, mul, vec, inv_eq L ξ hs, input_eq L ξ N.input, (N.path.streams L).eq]
  simp only [Net.Sites.normW, sites, weight, P]
  ring

lemma gradient (d : ℝ) (D : ℕ → p.Pos → Noise L → ℝ)
    (hd : ∀ s < p.run.steps, ∀ x ξ, cotan L s i x p.zero ξ = d * D s x ξ) :
    (N.sites L d).GradientW p.schedule D := by
  intro t ht ξ
  change (∑ x : p.Pos, ev L t (p.grad false (gain p i) x).1 ξ *
    ev L t (p.grad false (gain p i) x).2 ξ) = ∑ x : p.Pos,
      ((N.sites L d).scale t x * ((N.path.streams L).S x).valW p.schedule p.run.steps t ξ) * D t x ξ
  refine sum_congr rfl fun x _ => ?_
  have he : p.grad false (gain p i) x = (p.signal i x p.zero,
      .mul (p.inv i x (by unfold endRank; omega))
        (p.input i (by unfold endRank; omega) false x p.zero)) := by
    have hw : p.zero.val < p.width i := N.wide
    simp [grad, gain, N.op, hw]
  rw [he]
  dsimp only
  rw [mul, inv_eq L ξ ht.le, input_eq L ξ N.input, (N.path.streams L).eq,
    show ev L t (p.signal i x p.zero) ξ = cotan L t i x p.zero ξ from rfl, hd _ ht]
  simp only [sites]
  ring

def proj (s : ℕ) (x : p.Pos) :=
  rms L s i x * (N.path.streams L).c * (rms L s i x * rms L s i x *
    (((-1 / (p.width i : ℚ) : ℚ) : ℝ) *
      ∑ a : p.Col, if a.val < p.width i then moment L s (i,x,a,.dual p.zero) else 0))

lemma reverse (hs : s ≤ p.run.steps) (x : p.Pos) (ξ : Noise L) :
    edgeAt L s x p.zero (i,false) ξ =
      rms L s i x * (weight L s (gain p i) ξ * cotan L s i x p.zero ξ) +
      N.proj L s x * ((N.path.streams L).S x).valW p.schedule p.run.steps s ξ := by
  let r := p.back i+2
  let a := p.inv (r := r) i x (by unfold r back; omega)
  let dot : p.E r := scale (-1 / (p.width i : ℚ)) (total (p.width i) fun j =>
    .mom ⟨(i,x,j,.dual p.zero), Nat.lt_succ_self _⟩)
  have he : p.code (i,x,p.zero,.edge false) = .row (.mul a (plus
      (.mul (.vec (gain p i)) (p.incoming i x p.zero))
      (.mul (p.input (r := r) i (by unfold r back; omega) false x p.zero) (.mul (.mul a a) dot)))) := by
    simp only [code, edge]
    split <;> first | rfl | have := N.op; grind
  unfold edgeAt
  dsimp only
  rw [row L ξ he]
  erw [mul, plus_eq, mul, mul, mul, mul, vec, input_eq L ξ N.input,
    show ev L s (p.incoming i x p.zero) ξ = cotan L s i x p.zero ξ from rfl]
  change ev L s a ξ * (weight L s (gain p i) ξ * cotan L s i x p.zero ξ +
    val L s N.u x p.zero ξ * (ev L s a ξ * ev L s a ξ * ev L s dot ξ)) = _
  simp only [a, dot, inv_eq L ξ hs, scaled, total_eq, mom L ξ hs, (N.path.streams L).eq, proj]
  ring

end Norm

end TensorEngine.Core.AdamCompile.Plan.Support
