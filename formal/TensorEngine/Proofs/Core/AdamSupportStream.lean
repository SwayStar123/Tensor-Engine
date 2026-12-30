/- Normalize each stream by its lookup coefficient. In a gain gradient
   the projection multiplier in the sites is undone in the reverse bank. -/
import TensorEngine.Proofs.Core.AdamSupportMix
import TensorEngine.Proofs.TrainedSupport.ScheduledGain

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : Frame p) {s : ℕ} {i j : p.Key}

structure Streams (i : p.Key) where
  c : ℝ
  ne : c ≠ 0
  S : p.Pos → L.N.Stream
  lookup : ∀ x k, (S x).emb = L.key k → (p.layer k.1).op = .lookup
  eq : ∀ s x ξ, val L s i x p.zero ξ = c * (S x).valW L.σ p.run.steps s ξ

private lemma sum_eq {b : Bool} {u w : p.Key} (op : (p.layer i).op = .add)
    (hu : p.src i b = some u) (hw : p.src i (!b) = some w) (x : p.Pos) (ξ : Noise L) :
    val L s i x p.zero ξ = val L s u x p.zero ξ + val L s w x p.zero ξ := by
  have he : L.data.code (i,x,p.zero,.value) = .row (plus
      (L.data.input i (Nat.le_succ _) false x p.zero) (L.data.input i (Nat.le_succ _) true x p.zero)) := by
    simp only [code, forward, data_layer]
    split <;> first | rfl | grind
  unfold val
  erw [row L ξ he, plus_eq]
  cases b
  · erw [input_eq L ξ hu, input_eq L ξ hw]
    rfl
  · erw [input_eq L ξ hu, input_eq L ξ hw, add_comm]
    rfl

private lemma lookup_eq (op : (p.layer i).op = .lookup)
    (x : p.Pos) (a : p.Col) (e : a.val = L.ids x) (ha : a.val < p.fan i) (ξ : Noise L) :
    val L s i x p.zero ξ = coef p i * weight L s (i,a,p.zero) ξ := by
  have he : L.data.code (i,x,p.zero,.value) = .row (scale (p.layer i).group.scale (total (p.fan i)
      fun j => if j.val = L.ids x then .vec (i,j,p.zero) else .lit 0)) := by
    simp only [code, forward, data_layer]
    split <;> first | (simp only [beq_iff_eq]; rfl) | grind
  unfold val
  erw [row L ξ he, scaled, total_eq, sum_eq_single a]
  · rw [ite_eq_left ha, ite_eq_left e]
    rfl
  · intro j _ hj
    have hn : j.val ≠ L.ids x := fun h => hj (Fin.ext (h.trans e.symm))
    rw [ite_eq_right hn, lit, Rat.cast_zero, ite_self]
  · simp

def Carry.streams (path : Carry p i) : Streams L i := by
  induction path with
  | @seed i op ne ids =>
    have bounds (x : p.Pos) : L.ids x < p.fan i ∧ L.ids x < p.cap := by
      have hx := L.bounds x
      exact ⟨hx.trans_lt ids.1, hx.trans_lt ids.2⟩
    let id := fun x : p.Pos => (⟨L.ids x,(bounds x).2⟩ : p.Col)
    let empty : L.N.Mix false :=
      ⟨0,Fin.elim0,Fin.elim0,Fin.elim0,Fin.elim0,fun j => j.elim0⟩
    have free (x : p.Pos) : L.N.vinit (L.key (i,id x,p.zero)) = none := by
      rw [L.init]
      simp [vstart, op]
    refine ⟨_,coef_ne ne,fun x => ⟨L.key (i,id x,p.zero),free x,empty⟩,fun _ _ h => L.inj h ▸ op,?_⟩
    intro s x ξ
    rw [lookup_eq L op x (id x) rfl (bounds x).1]
    simp [Net.Stream.valW, Net.Mix.outW, empty, weight, P]
  | add op b u w prev write lin _ A =>
    refine ⟨A.c,A.ne,fun x => ⟨(A.S x).emb,(A.S x).free,
      join L (A.S x).writes (forwardMix L lin x p.zero A.c⁻¹)⟩, A.lookup, ?_⟩
    intro s x ξ
    rw [sum_eq L op prev write, A.eq]
    simp only [Net.Stream.valW, join_out, forward_out]
    have := A.ne
    field_simp
    ring

namespace Norm

variable (N : Norm p i)

def gain (p : Plan) (i : p.Key) : p.Tile := (i,p.zero,p.zero)

include N in
lemma init : L.N.vinit (L.key (gain p i)) = some ((p.layer i).group.baseScale : ℝ) := by
  rw [L.init]
  simp [gain, vstart, N.op]

def sites (d : ℝ) : L.N.Sites p.run.steps where
  n := p.run.ids.size
  S := (N.path.streams L).S
  scale := fun t x => d * rms L t i x * (N.path.streams L).c
  gain := L.key (gain p i)
  base := (p.layer i).group.baseScale
  init := N.init L
  ne := by exact_mod_cast N.pos.ne'

lemma oriented (s : ℕ) (x : p.Pos) :
    0 < (N.sites L 1).scale s x * (N.path.streams L).c := by
  simp only [sites, one_mul, mul_assoc]
  exact mul_pos (rms_pos L _ _ _) (mul_self_pos.mpr (N.path.streams L).ne)

lemma norm_eq (hs : s ≤ p.run.steps) (d : ℝ) (x : p.Pos) (ξ : Noise L) :
    d * val L s i x p.zero ξ = (N.sites L d).normW L.σ s x ξ := by
  have he : L.data.code (i,x,p.zero,.value) = .row (.mul (.vec (gain p i))
      (.mul (L.data.inv i x (Nat.lt_succ_self _)) (L.data.input i (Nat.le_succ _) false x p.zero))) := by
    simp only [code, forward, data_layer]
    split <;> first | rfl | have := N.op; grind
  unfold val
  erw [row L ξ he, mul, mul, vec, inv_eq L ξ hs, input_eq L ξ N.input, (N.path.streams L).eq]
  simp only [Net.Sites.normW, sites, weight, P]
  ring

lemma gradient (d : ℝ) (D : ℕ → p.Pos → Noise L → ℝ)
    (hd : ∀ s < p.run.steps, ∀ x ξ, cotan L s i x p.zero ξ = d * D s x ξ) :
    ∀ t < p.run.steps, L.active t → (N.sites L d).GradientAt L.σ t (D t) := by
  intro t ht active ξ
  rw [show (N.sites L d).gain = L.key (gain p i) from rfl, L.grad t ht active]
  simp only [copied]
  refine sum_congr rfl fun x _ => ?_
  have he : L.data.grad false (gain p i) x = (L.data.signal i x p.zero,
      .mul (L.data.inv i x (by unfold endRank; omega))
        (L.data.input i (by unfold endRank; omega) false x p.zero)) := by
    have hw : p.zero.val < p.width i := N.wide
    simp [grad, gain, N.op, data_layer, data_width, zero]
    exact ⟨decide_eq_true hw, by change (p.zero == p.zero) = true; simp⟩
  rw [he]
  dsimp only
  rw [mul, inv_eq L ξ ht.le, input_eq L ξ N.input, (N.path.streams L).eq,
    show ev L t (L.data.signal i x p.zero) ξ = cotan L t i x p.zero ξ from rfl, hd _ ht]
  simp only [sites]
  ring

def proj (s : ℕ) (x : p.Pos) :=
  rms L s i x * (N.path.streams L).c * (rms L s i x * rms L s i x *
    (((-1 / (p.width i : ℚ) : ℚ) : ℝ) *
      ∑ a : p.Col, if a.val < p.width i then moment L s (i,x,a,.dual p.zero) else 0))

lemma reverse (hs : s ≤ p.run.steps) (x : p.Pos) (ξ : Noise L) :
    edgeAt L s x p.zero (i,false) ξ =
      rms L s i x * (weight L s (gain p i) ξ * cotan L s i x p.zero ξ) +
      N.proj L s x * ((N.path.streams L).S x).valW L.σ p.run.steps s ξ := by
  let r := L.data.back i+2
  let a := L.data.inv (r := r) i x (by unfold r back; omega)
  let dot : L.data.E r := scale (-1 / (p.width i : ℚ)) (total (p.width i) fun j =>
    .mom ⟨(i,x,j,.dual p.zero), Nat.lt_succ_self _⟩)
  have he : L.data.code (i,x,p.zero,.edge false) = .row (.mul a (plus
      (.mul (.vec (gain p i)) (L.data.incoming i x p.zero))
      (.mul (L.data.input (r := r) i (by unfold r back; omega) false x p.zero) (.mul (.mul a a) dot)))) := by
    simp only [code, edge, data_layer]
    split <;> first | rfl | have := N.op; grind
  unfold edgeAt
  dsimp only
  erw [row L ξ he]
  erw [mul, plus_eq, mul, mul, mul, mul, vec, input_eq L ξ N.input,
    show ev L s (L.data.incoming i x p.zero) ξ = cotan L s i x p.zero ξ from rfl]
  change ev L s a ξ * (weight L s (gain p i) ξ * cotan L s i x p.zero ξ +
    val L s N.u x p.zero ξ * (ev L s a ξ * ev L s a ξ * ev L s dot ξ)) = _
  simp only [a, dot, inv_eq L ξ hs, scaled, (N.path.streams L).eq, proj]
  erw [total_eq]
  simp only [mom L ξ hs]
  ring!

end Norm

end TensorEngine.Core.AdamCompile.Plan.Support
