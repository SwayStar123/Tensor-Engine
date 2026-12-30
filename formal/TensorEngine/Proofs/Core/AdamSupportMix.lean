/- Tile sums, including the complete reverse bank at a shared gain. -/
import TensorEngine.Proofs.Core.AdamSupportRows
import TensorEngine.Proofs.TrainedSupport.ScheduledRays

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : Frame p) {s : ℕ} {i j : p.Key}

variable {b : Bool}

def join (m n : L.N.Mix b) : L.N.Mix b where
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

lemma join_out (m n : L.N.Mix b) (ξ : Noise L) :
    (join L m n).outW L.σ p.run.steps s ξ = m.outW L.σ p.run.steps s ξ + n.outW L.σ p.run.steps s ξ := by
  unfold Net.Mix.outW
  erw [← Equiv.sum_comp (finSumFinEquiv (m := m.n) (n := n.n)), Fintype.sum_sum_type]
  simp only [join, Function.comp_apply, Equiv.symm_apply_apply, Sum.elim_inl, Sum.elim_inr]

def forwardMix (h : (p.layer i).op = .linear) (x : p.Pos) (a : p.Col) (c : ℝ) :
    L.N.Mix false where
  n := p.cap
  tag := fun j => L.tag (i,x,a,.aux j)
  key := fun j => (i,a,j)
  input := fun j => L.copy ((scale (p.layer i).group.scale (L.data.input i (Nat.le_refl _) false x j)).lower L.δ)
  coeff := fun j => if j.val < p.fan i then c else 0
  use := by
    intro j
    apply L.fwd (i,x,a,.aux j)
    simp only [code]
    simp only [fAux, data_layer, h]
    rfl

def reverseMix (h : (p.layer i).op = .linear) (x : p.Pos) (a : p.Col) (c : ℝ) :
    L.N.Mix true where
  n := p.cap
  tag := fun j => L.tag (i,x,j,.dual a)
  key := fun j => (i,j,a)
  input := fun j => L.copy ((scale (p.layer i).group.scale
    (L.data.incoming i x j)).lower L.δ)
  coeff := fun j => if j.val < p.width i then c else 0
  use := by
    intro j
    refine L.bwd (i,x,j,.dual a) (i,j,a) (scale (p.layer i).group.scale
      (.get ⟨(i,x,j,.cot), Nat.lt_succ_self _⟩)) ?_
    simp only [code]
    simp only [dual, data_layer, h]
    rfl

variable (h : (p.layer i).op = .linear) (x : p.Pos) (a : p.Col)

lemma forward_out (c : ℝ) (ξ : Noise L) :
    (forwardMix L h x a c).outW L.σ p.run.steps s ξ = c * val L s i x a ξ := by
  have he : L.data.code (i,x,a,.value) = .row (total (p.fan i)
      fun j => .get ⟨(i,x,a,.aux j), Nat.lt_succ_self _⟩) := by
    simp only [code, forward, data_layer]
    split <;> first | rfl | grind
  unfold val
  erw [row L ξ he, total_eq, mul_sum]
  exact sum_congr rfl fun j _ => by
    simp only [forwardMix]
    split <;> first | rfl | simp

lemma reverse_out (c : ℝ) (ξ : Noise L) (slot : Bool) :
    (reverseMix L h x a c).outW L.σ p.run.steps s ξ = c * edgeAt L s x a (i,slot) ξ := by
  have he : L.data.code (i,x,a,.edge slot) = .row (total (p.width i)
      fun j => .get ⟨(i,x,j,.dual a), Nat.lt_succ_self _⟩) := by
    simp only [code, edge, data_layer]
    split <;> first | rfl | grind
  unfold edgeAt
  dsimp only
  erw [row L ξ he, total_eq, mul_sum]
  exact sum_congr rfl fun j _ => by
    simp only [reverseMix]
    split <;> first | rfl | simp

def fwd (w : 0 < p.fan i) : L.N.Channel p.run.ids.size false where
  row := fun y => forwardMix L h y a 1
  pick := fun _ => ⟨p.zero, by simp [forwardMix, zero, w], fun j e => (Prod.mk.inj (Prod.mk.inj e).2).2⟩
  key := (i,a,p.zero)
  shared := fun _ => rfl
  pos := fun _ => by simp [forwardMix, zero, w]

def bwd (w : 0 < p.width i) {c : ℝ} (hc : 0 < c) : L.N.Channel p.run.ids.size true where
  row := fun y => reverseMix L h y a c
  pick := fun _ => ⟨p.zero, by simp [reverseMix, zero, w, hc.ne'],
    fun j e => (Prod.mk.inj (Prod.mk.inj e).2).1⟩
  key := (i,p.zero,a)
  shared := fun _ => rfl
  pos := fun _ => by simp [reverseMix, zero, w, hc]

lemma fwd_in (w : 0 < p.fan i) (e : p.src i false = some j) (ξ : Noise L) :
    P L s ((fwd L h a w).src x) ξ = coef p i * val L s j x p.zero ξ :=
  (copied L ξ _).trans ((scaled L ξ (p.layer i).group.scale (L.data.input i (Nat.le_refl _) false x p.zero)).trans
    (congrArg (coef p i * ·) (input_eq L ξ e _ x p.zero)))

lemma bwd_in (w : 0 < p.width i) {c : ℝ} (hc : 0 < c) (ξ : Noise L) :
    P L s ((bwd L h a w hc).src x) ξ = coef p i * cotan L s i x p.zero ξ :=
  (copied L ξ _).trans (scaled L ξ (p.layer i).group.scale (L.data.incoming i x p.zero))

namespace Fork

variable (f : Fork p i)

def dy := bwd L f.down a f.wd (coef_pos f.sv)
def actChan := fwd L f.left a f.fu
def linChan := fwd L f.right a f.fv

lemma dy_eq (ξ : Noise L) :
    ((f.dy L a).row x).outW L.σ p.run.steps s ξ = coef p f.v * cotan L s i x a ξ := by
  rw [single L ξ (by rw [f.mul]; decide) f.only]
  exact reverse_out L f.down x a _ ξ false

lemma active_eq (ξ : Noise L) :
    ((f.actChan L a).row x).outW L.σ p.run.steps s ξ = val L s f.u x a ξ :=
  (forward_out L f.left x a 1 ξ).trans (one_mul _)

lemma linear_eq (ξ : Noise L) :
    ((f.linChan L a).row x).outW L.σ p.run.steps s ξ = val L s f.v x a ξ :=
  (forward_out L f.right x a 1 ξ).trans (one_mul _)

end Fork

end TensorEngine.Core.AdamCompile.Plan.Support
