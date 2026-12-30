/- Tile sums, including the complete reverse bank at a shared gain. -/
import TensorEngine.Proofs.Core.AdamSupportRows
import TensorEngine.Proofs.TrainedSupport.ScheduledRays

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : p.Library) {s : ℕ} {i j : p.Key}

variable {b : Bool}

def join (m n : (net L).Mix b) : (net L).Mix b where
  n := m.n + n.n
  tag := Sum.elim m.tag n.tag ∘ finSumFinEquiv.symm
  key := Sum.elim m.key n.key ∘ finSumFinEquiv.symm
  input := Sum.elim m.input n.input ∘ finSumFinEquiv.symm
  coeff := Sum.elim m.coeff n.coeff ∘ finSumFinEquiv.symm
  use := by
    intro k
    obtain ⟨j,rfl⟩ := finSumFinEquiv.surjective k
    simp only [Function.comp_apply, Equiv.symm_apply_apply]
    cases j with
    | inl l => exact m.use l
    | inr l => exact n.use l

lemma join_out (m n : (net L).Mix b) (ξ : Noise L) :
    (join L m n).outW p.schedule p.run.steps s ξ = m.outW p.schedule p.run.steps s ξ + n.outW p.schedule p.run.steps s ξ := by
  unfold Net.Mix.outW
  erw [← Equiv.sum_comp (finSumFinEquiv (m := m.n) (n := n.n)), Fintype.sum_sum_type]
  simp only [join, Function.comp_apply, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr]

def forwardMix (h : (p.layer i).op = .linear) (x : p.Pos) (a : p.Col) (c : ℝ) :
    (net L).Mix false where
  n := p.cap
  tag := fun j => (i,x,a,.aux j)
  key := fun j => (i,a,j)
  input := fun j => (scale (p.layer i).group.scale (p.input i (Nat.le_refl _) false x j)).lower L.floors
  coeff := fun j => if j.val < p.fan i then c else 0
  use := by
    intro j
    change (p.fAux i x a j).ins L = _
    simp only [fAux, h]
    rfl

def reverseMix (h : (p.layer i).op = .linear) (x : p.Pos) (a : p.Col) (c : ℝ) :
    (net L).Mix true where
  n := p.cap
  tag := fun j => (i,x,j,.dual a)
  key := fun j => (i,j,a)
  input := fun j => (scale (p.layer i).group.scale
    (p.incoming i x j)).lower L.floors
  coeff := fun j => if j.val < p.width i then c else 0
  use := by
    intro j
    change (p.dual i x j a).ins L = _
    simp only [dual, h]
    rfl

variable (h : (p.layer i).op = .linear) (x : p.Pos) (a : p.Col)

lemma forward_out (c : ℝ) (ξ : Noise L) :
    (forwardMix L h x a c).outW p.schedule p.run.steps s ξ = c * val L s i x a ξ := by
  have he : p.code (i,x,a,.value) = .row (total (p.fan i)
      fun j => .get ⟨(i,x,a,.aux j), Nat.lt_succ_self _⟩) := by
    simp only [code, forward]
    split <;> first | rfl | grind
  unfold val
  rw [row L ξ he, total_eq, mul_sum]
  exact sum_congr rfl fun j _ => by
    simp only [forwardMix]
    split <;> first | rfl | simp

lemma reverse_out (c : ℝ) (ξ : Noise L) (slot : Bool) :
    (reverseMix L h x a c).outW p.schedule p.run.steps s ξ = c * edgeAt L s x a (i,slot) ξ := by
  have he : p.code (i,x,a,.edge slot) = .row (total (p.width i)
      fun j => .get ⟨(i,x,j,.dual a), Nat.lt_succ_self _⟩) := by
    simp only [code, edge]
    split <;> first | rfl | grind
  unfold edgeAt
  dsimp only
  rw [row L ξ he, total_eq, mul_sum]
  exact sum_congr rfl fun j _ => by
    simp only [reverseMix]
    split <;> first | rfl | simp

def fwd (w : 0 < p.fan i) : (net L).Channel p.run.ids.size false where
  row := fun y => forwardMix L h y a 1
  pick := fun _ => ⟨p.zero, by simp [forwardMix, zero, w], fun j e => (Prod.mk.inj (Prod.mk.inj e).2).2⟩
  key := (i,a,p.zero)
  shared := fun _ => rfl
  pos := fun _ => by simp [forwardMix, zero, w]

def bwd (w : 0 < p.width i) {c : ℝ} (hc : 0 < c) : (net L).Channel p.run.ids.size true where
  row := fun y => reverseMix L h y a c
  pick := fun _ => ⟨p.zero, by simp [reverseMix, zero, w, hc.ne'],
    fun j e => (Prod.mk.inj (Prod.mk.inj e).2).1⟩
  key := (i,p.zero,a)
  shared := fun _ => rfl
  pos := fun _ => by simp [reverseMix, zero, w, hc]

lemma fwd_in (w : 0 < p.fan i) (e : p.src i false = some j) (ξ : Noise L) :
    P L s ((fwd L h a w).src x) ξ = coef p i * val L s j x p.zero ξ :=
  (scaled L ξ (p.layer i).group.scale (p.input i (Nat.le_refl _) false x p.zero)).trans
    (congrArg (coef p i * ·) (input_eq L ξ e _ x p.zero))

lemma bwd_in (w : 0 < p.width i) {c : ℝ} (hc : 0 < c) (ξ : Noise L) :
    P L s ((bwd L h a w hc).src x) ξ = coef p i * cotan L s i x p.zero ξ :=
  scaled L ξ (p.layer i).group.scale (p.incoming i x p.zero)

namespace Fork

variable (f : Fork p i)

def dy := bwd L f.down a f.wd (coef_pos f.sv)
def actChan := fwd L f.left a f.fu
def linChan := fwd L f.right a f.fv

lemma dy_eq (ξ : Noise L) :
    ((f.dy L a).row x).outW p.schedule p.run.steps s ξ = coef p f.v * cotan L s i x a ξ := by
  rw [single L ξ (by rw [f.mul]; decide) f.only]
  exact reverse_out L f.down x a _ ξ false

lemma active_eq (ξ : Noise L) :
    ((f.actChan L a).row x).outW p.schedule p.run.steps s ξ = val L s f.u x a ξ :=
  (forward_out L f.left x a 1 ξ).trans (one_mul _)

lemma linear_eq (ξ : Noise L) :
    ((f.linChan L a).row x).outW p.schedule p.run.steps s ξ = val L s f.v x a ξ :=
  (forward_out L f.right x a 1 ξ).trans (one_mul _)

end Fork

end TensorEngine.Core.AdamCompile.Plan.Support
