/- Extract the principal readout term of a down-transpose input, keeping
   every residual RMS correction and every other transpose as Skip. -/
import TensorEngine.Proofs.Core.AdamSupportHead

open Finset
noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan.Support

open Programs Programs.AdamNet

variable {p : Plan} (L : p.Library) {s : ℕ} {i j : p.Key}

private lemma backs (x : p.Pos) (g v : p.Tile) {c : ℝ} (hg : (net L).vinit g = some c)
    (us : List p.Use) (h : us.all (fun z => (p.layer z.1).op == .linear)) :
    (net L).SkipW p.schedule p.run.steps s v (fun ξ => weight L s g ξ *
      (us.map fun u => edgeAt L s x p.zero u ξ).sum) := by
  induction us with
  | nil =>
    simp only [List.map_nil, List.sum_nil, mul_zero]
    exact .zero
  | cons u us ih =>
    simp only [List.all_cons, Bool.and_eq_true, beq_iff_eq] at h
    simp only [List.map_cons, List.sum_cons, mul_add]
    refine .add ?_ (ih h.2)
    have he : edgeAt L s x p.zero u = (reverseMix L h.1 x p.zero 1).outW p.schedule p.run.steps s := by
      funext ξ
      exact ((reverse_out L h.1 x p.zero 1 ξ u.2).trans (one_mul _)).symm
    rw [he]
    exact .back _ _ _ hg

lemma Norm.skip (N : Norm p i) (hs : s ≤ p.run.steps) (x : p.Pos)
    (h : (p.uses i).all fun z => (p.layer z.1).op == .linear)
    {v : p.Tile} (hv : (p.layer v.1).op = .readout) :
    (net L).SkipW p.schedule p.run.steps s v (edgeAt L s x p.zero (i,false)) := by
  have he : (N.path.streams L |>.S x).emb ≠ v := by
    intro e
    have := (N.path.streams L).lookup x
    rw [e, hv] at this
    contradiction
  rw [funext (N.reverse L hs x)]
  refine .add (.mul _ ?_) (.mul _ (.stream _ he))
  simp only [collect L _ (show (p.layer i).op ≠ .readout by rw [N.op]; decide)]
  exact backs L x _ _ (N.init L) _ h

/-- All functions are on the *same* ket. Only the leading final RMS
    factor is singled out; the other terms need not be small or vanish. -/
structure Pull (i : p.Key) where
  last : p.Key
  N : Norm p last
  C : CE p last
  v : p.Col
  sign : ∀ t x, 0 < C.score L t x v
  rest : ℕ → p.Pos → Noise L → ℝ
  skip : ∀ t ≤ p.run.steps, ∀ x, (net L).SkipW p.schedule p.run.steps t (C.col v) (rest t x)
  eq : ∀ t ≤ p.run.steps, ∀ x ξ, cotan L t i x p.zero ξ =
    rms L t last x * (weight L t (Norm.gain p last) ξ * C.pull L t x ξ) + rest t x ξ

def Tail.pull (path : Tail p i) (h : (p.layer i).op ≠ .readout) : Pull L i := by
  induction path with
  | last j only N C v real unused =>
    refine ⟨j,N,C,v,?_,fun t x ξ => N.proj L t x * ((N.path.streams L).S x).valW p.schedule p.run.steps t ξ,
      fun t _ x => .mul _ (.stream _ (C.fresh L _ x _)),?_⟩
    · intro t x
      have hy : p.run.targets.getD x.val 0 ≠ v.val := by
        simpa using List.all_eq_true.mp unused x (by simp)
      exact C.score_pos L t x real hy.symm
    · intro t ht x ξ
      rw [single L ξ h only, N.reverse L ht, C.pull_eq L (by rw [N.op]; decide) ht]
  | next j b only add _ ih =>
    let A := ih (by rw [add]; decide)
    refine ⟨A.last,A.N,A.C,A.v,A.sign,A.rest,A.skip,?_⟩
    intro t ht x ξ
    rw [single L ξ h only, add_back L ξ add, A.eq _ ht]
  | split j b k both add N hb _ ih =>
    let A := ih (by rw [add]; decide)
    refine ⟨A.last,A.N,A.C,A.v,A.sign,fun t x ξ => A.rest t x ξ + edgeAt L t x p.zero (k,false) ξ,
      fun t ht x => .add (A.skip t ht x) (N.skip L ht x hb A.C.op),?_⟩
    intro t ht x ξ
    rw [pair L ξ h both, add_back L ξ add, A.eq _ ht, add_assoc]

end TensorEngine.Core.AdamCompile.Plan.Support
